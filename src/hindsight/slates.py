"""Ranked lists, judged from logged lists.

Two estimators, chosen by how the outcome was recorded:

* `outcomes="position"` (item-position): each position has its own outcome. A position is weighted
  by candidate / logged probability of the logged item *at that position* (marginal
  probabilities). Unbiased if an outcome at one position does not depend on the other items shown.
* `outcomes="list"`: one outcome per list, repeated on every row. The list is weighted by the
  product of its positions' weights, which needs *chain-rule* probabilities: each one conditional
  on the items already placed above. Nothing is assumed about user behaviour, and the chain rule
  can be partly checked, because then every position's weight averages 1 whatever happened above.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from .config import ReleasePolicy
from .data import (
    MAX_ROWS,
    Float,
    Hash,
    _columns_of,
    _join_batches,
    _read,
    _slices,
    fingerprint_rows,
)
from .errors import ContractError
from .weighted import (
    Accumulator,
    Bool,
    UniqueIds,
    first_true,
    judge,
    numeric,
    require_no_segments,
    require_text,
    unit_hashes,
)

MAX_POSITIONS = 50
ROWS = 16_384
POSITION, ITEM, PROBABILITY = "position", "item", "probability"
Outcomes = Literal["position", "list"]
ASSUMPTIONS: dict[str, str] = {
    "position": (
        "a click (or other outcome) on one position depends only on the item there, the position "
        "and the request, not on the other items shown. If items compete with or help each other, "
        "this answer can be confidently wrong, and the log cannot reveal it."
    ),
    "list": (
        "each logged and candidate probability is the chance of that item at that position given "
        "the items already placed above it. Nothing is assumed about how people react to a list."
    ),
}


@dataclass(frozen=True)
class SlateBatch:
    """Whole decisions, one row each and one column per position."""

    weight: Float  # n x positions: candidate / logged probability of the logged item
    outcomes: Float  # n x positions x metrics; in "list" mode, read from position 1
    present: Bool  # n x positions
    unit: Hash
    forced: float = 0.0  # candidate probability of choices the log could never have made
    rows: int = 0  # filled positions that `forced` is a share of


def log_fingerprint(path: Path, policy: ReleasePolicy) -> str:
    """Identity of a ranked-list log for the candidate budget (see data.log_fingerprint)."""
    types = {
        policy.columns.id: pa.string(),
        POSITION: pa.float64(),
        ITEM: pa.string(),
        policy.columns.propensity: pa.float64(),
    }
    return fingerprint_rows(path, types, "slates")


class _Reader:
    def __init__(self, logs: Path, candidate: Path, policy: ReleasePolicy, outcomes: Outcomes):
        c = policy.columns
        self.logs, self.candidate, self.policy, self.mode = logs, candidate, policy, outcomes
        self.metrics = [m.name for m in policy.metrics]
        reserved = {c.id, c.propensity, POSITION, ITEM}
        if (
            len(reserved) != 4
            or reserved & set(self.metrics)
            or c.cluster in (reserved - {c.id}) | set(self.metrics)
        ):
            raise ContractError(
                f"The id, propensity, '{POSITION}', '{ITEM}', metric and cluster columns "
                "must all differ"
            )
        needed = [c.id, POSITION, ITEM, c.propensity, *self.metrics]
        if c.cluster and c.cluster not in needed:
            needed.append(c.cluster)
        for path, wanted in ((logs, needed), (candidate, [c.id, POSITION, ITEM, PROBABILITY])):
            missing = [n for n in wanted if n not in _columns_of(path)]
            if missing:
                raise ContractError(f"{path.name} is missing columns: {', '.join(missing)}")
        text = {c.id, ITEM, c.cluster}
        self.log_types = {n: pa.string() if n in text else pa.float64() for n in needed}
        self.cand_types = {
            c.id: pa.string(),
            POSITION: pa.float64(),
            ITEM: pa.string(),
            PROBABILITY: pa.float64(),
        }
        self.varies_within = np.zeros(len(self.metrics), bool)
        self.long_lists = False
        self.low = np.full(len(self.metrics), np.inf)
        self.high = np.full(len(self.metrics), -np.inf)

    def _rows(self) -> Iterator[tuple[pa.RecordBatch, int]]:
        """Validated rows as one table: log columns plus the candidate's probability."""
        c = self.policy.columns
        logs = _slices(_read(self.logs, self.log_types), ROWS)
        cands = _slices(_read(self.candidate, self.cand_types), ROWS)
        start = 0
        while True:
            log, cand = next(logs, None), next(cands, None)
            if log is None and cand is None:
                break
            if log is None or cand is None or log.num_rows != cand.num_rows:
                raise ContractError("Decision log and candidate file have different row counts")
            if start + log.num_rows > MAX_ROWS:
                raise ContractError(f"Decision log has more than {MAX_ROWS:,} rows")
            for batch, path in ((log, self.logs), (cand, self.candidate)):
                require_text(batch, c.id, start, path)
                require_text(batch, ITEM, start, path)
            position = numeric(log, [POSITION], start, self.logs)[:, 0]
            other = numeric(cand, [POSITION], start, self.candidate)[:, 0]
            wrong = (position != np.round(position)) | (position < 1) | (position > MAX_POSITIONS)
            if wrong.any():
                raise ContractError(
                    f"Position at row {first_true(wrong, start)} must be a whole number from 1 "
                    f"to {MAX_POSITIONS}"
                )
            differ = (
                pc.not_equal(log.column(c.id), cand.column(c.id)).to_numpy(zero_copy_only=False)
                | pc.not_equal(log.column(ITEM), cand.column(ITEM)).to_numpy(zero_copy_only=False)
                | (position != other)
            )
            if differ.any():
                raise ContractError(
                    f"Decision id, position or item differ at row {first_true(differ, start)}: "
                    "both files must list the same rows in the same order"
                )
            p = numeric(log, [c.propensity], start, self.logs)[:, 0]
            if ((p <= 0) | (p > 1)).any():
                row = first_true((p <= 0) | (p > 1), start)
                raise ContractError(f"Propensity at row {row} is outside (0, 1]")
            q = numeric(cand, [PROBABILITY], start, self.candidate)[:, 0]
            if ((q < 0) | (q > 1)).any():
                row = first_true((q < 0) | (q > 1), start)
                raise ContractError(f"Candidate probability at row {row} is outside [0, 1]")
            numeric(log, self.metrics, start, self.logs)
            if c.cluster:
                require_text(log, c.cluster, start, self.logs)
            candidate = pa.array(q)
            schema = log.schema.append(pa.field("_candidate", candidate.type))
            yield pa.RecordBatch.from_arrays([*log.columns, candidate], schema=schema), start
            start += log.num_rows
        if start == 0:
            raise ContractError("Decision log is empty")

    def batches(self) -> Iterator[SlateBatch]:
        unique = UniqueIds(self.policy.columns.id)
        held: pa.RecordBatch | None = None
        decisions = 0
        start = 0
        for log, offset in self._rows():
            held = log if held is None else _join_batches([held, log])
            start = offset + log.num_rows - held.num_rows
            # The last list may continue in the next batch, so it waits.
            cut = int(self._starts(held, start)[-1])
            if cut:
                batch = self._pack(held.slice(0, cut), start, decisions, unique)
                decisions += len(batch.unit)
                yield batch
                held = held.slice(cut)
                start += cut
            elif held.num_rows > MAX_POSITIONS:
                raise ContractError(f"Decision at row {start + 1} has too many rows")
        assert held is not None  # noqa: S101 - _rows raises on an empty log
        yield self._pack(held, start, decisions, unique)
        unique.check()

    def _starts(self, batch: pa.RecordBatch, start: int) -> np.ndarray:
        """First row of every list, having checked that positions count 1, 2, 3, ..."""
        ids = batch.column(self.policy.columns.id)
        new = np.ones(batch.num_rows, bool)
        if batch.num_rows > 1:
            new[1:] = pc.not_equal(ids.slice(1), ids.slice(0, batch.num_rows - 1)).to_numpy(
                zero_copy_only=False
            )
        starts = np.flatnonzero(new)
        position = batch.column(POSITION).to_numpy(zero_copy_only=False)
        expected = np.arange(batch.num_rows) - starts[np.cumsum(new) - 1] + 1
        wrong = position != expected
        if wrong.any():
            raise ContractError(
                f"Position at row {first_true(wrong, start)} is out of order: the rows of a "
                "decision must be together, with positions 1, 2, 3 and so on"
            )
        return starts

    def _pack(self, batch: pa.RecordBatch, start: int, first: int, unique: UniqueIds) -> SlateBatch:
        c = self.policy.columns
        starts = self._starts(batch, start)
        n, rows = len(starts), batch.num_rows
        unique.add(batch.column(c.id).take(pa.array(starts)), starts + start)
        lengths = np.diff(np.r_[starts, rows])
        decision = np.repeat(np.arange(n), lengths)
        slot = np.arange(rows) - starts[decision]
        width = int(lengths.max())
        head = starts[decision]

        p = batch.column(c.propensity).to_numpy(zero_copy_only=False)
        q = batch.column("_candidate").to_numpy(zero_copy_only=False)
        y = numeric(batch, self.metrics, start, self.logs)
        if self.mode == "list":
            wrong = (y != y[head]).any(axis=1)
            if wrong.any():
                raise ContractError(
                    f"A whole-list outcome changes within a decision at row "
                    f"{first_true(wrong, start)}; repeat the list's value on each of its rows"
                )
        self.varies_within |= (y != y[head]).any(axis=0)
        self.long_lists |= bool((lengths > 1).any())
        self.low = np.minimum(self.low, y.min(axis=0))
        self.high = np.maximum(self.high, y.max(axis=0))

        unit = unit_hashes(batch, c.cluster, 0, start, self.logs)
        if c.cluster:
            wrong = unit != unit[head]
            if wrong.any():
                raise ContractError(
                    f"Column '{c.cluster}' changes within a decision at row "
                    f"{first_true(wrong, start)}"
                )
            unit = unit[starts]
        else:
            unit = unit_hashes(batch.slice(0, n), None, first, start, self.logs)

        weight = np.zeros((n, width))
        outcomes = np.zeros((n, width, len(self.metrics)))
        present = np.zeros((n, width), bool)
        weight[decision, slot] = q / p
        outcomes[decision, slot] = y
        present[decision, slot] = True
        forced = float((1 - q)[p >= 1 - 1e-9].sum())
        return SlateBatch(weight, outcomes, present, unit, forced, rows)

    def check_recording(self) -> None:
        if self.mode != "position" or not self.long_lists:
            return
        # A per-list value copied onto each row would be counted once per position.
        flat = [
            name
            for name, varies, low, high in zip(
                self.metrics, self.varies_within, self.low, self.high, strict=True
            )
            if not varies and low < high
        ]
        if flat:
            raise ContractError(
                f"Metric '{flat[0]}' never differs between the positions of one list, so it looks "
                "like a whole-list outcome. Evaluate with outcomes='list' (and chain-rule "
                "probabilities), or record the metric per position"
            )


def judge_slates(
    batches: Iterable[SlateBatch],
    policy: ReleasePolicy,
    *,
    outcomes: Outcomes = "position",
    clustered: bool = False,
    previous_candidates: int = 0,
    same_rules: bool = True,
) -> dict[str, Any]:
    """The verdict from already validated batches (used by files and simulations)."""
    require_no_segments(policy)
    whole = outcomes == "list"
    accumulator = Accumulator(
        policy,
        parts=1 if whole else MAX_POSITIONS,
        tests=2 * MAX_POSITIONS if whole else 0,
    )
    for batch in batches:
        if not whole:
            accumulator.add(
                batch.weight,
                batch.outcomes,
                batch.unit,
                present=batch.present,
                forced=batch.forced,
                rows=batch.rows or int(batch.present.sum()),
            )
            continue
        ratio = np.where(batch.present, batch.weight, 1.0)
        excess = ratio - 1
        above = np.cumsum(excess, axis=1) - excess
        # If the probabilities follow the chain rule, each of these averages zero.
        tests = np.zeros((len(ratio), 2 * MAX_POSITIONS))
        width = ratio.shape[1]
        tests[:, :width] = excess
        tests[:, MAX_POSITIONS : MAX_POSITIONS + width] = excess * above
        accumulator.add(
            ratio.prod(axis=1, keepdims=True),
            batch.outcomes[:, :1],
            batch.unit,
            tests=tests,
            forced=batch.forced,
            rows=batch.rows or int(batch.present.sum()),
        )
    return judge(
        accumulator.finish(),
        policy,
        kind="slates",
        assumption=ASSUMPTIONS[outcomes],
        clustered=clustered,
        previous_candidates=previous_candidates,
        same_rules=same_rules,
    )


def evaluate_slates(
    logs: Path,
    candidate: Path,
    policy: ReleasePolicy,
    previous_candidates: int = 0,
    same_rules: bool = True,
    *,
    outcomes: Outcomes = "position",
) -> dict[str, Any]:
    """Judge a candidate ranking. Raises ContractError for files that break the contract."""
    if outcomes not in ASSUMPTIONS:
        raise ContractError("outcomes must be 'position' or 'list'")
    require_no_segments(policy)
    reader = _Reader(Path(logs), Path(candidate), policy, outcomes)

    def checked() -> Iterator[SlateBatch]:
        yield from reader.batches()
        reader.check_recording()

    return judge_slates(
        checked(),
        policy,
        outcomes=outcomes,
        clustered=policy.columns.cluster is not None,
        previous_candidates=previous_candidates,
        same_rules=same_rules,
    )
