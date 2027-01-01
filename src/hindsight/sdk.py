"""Developer kit: explore, log, export, and run a rollout.

The estimators are only as good as the log. The pieces here exist so that the probability written
down is the one that was really used, and so that nothing is lost or counted twice on the way.
"""

from __future__ import annotations

import hashlib
import http.client
import io
import json
import logging
import math
import numbers
import os
import tempfile
import threading
import time
import urllib.error
import urllib.request
import uuid
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal
from urllib.parse import quote, urlsplit

import numpy as np
import numpy.typing as npt
import pyarrow as pa
import pyarrow.csv as pacsv
import pyarrow.parquet as pq

from .errors import ContractError

__all__ = [
    "Choice",
    "DecisionLogger",
    "Explorer",
    "ExportReport",
    "FlushResult",
    "ReportError",
    "RolloutReporter",
    "assign",
    "write_candidate",
]

log = logging.getLogger("hindsight")

Arm = Literal["candidate", "control"]
Value = float | int | str
Scores = Mapping[str, float] | Sequence[float] | npt.NDArray[Any]
MAX_ACTIONS = 1000
# Text that the CSV reader turns into "missing", which would corrupt ids, actions and segments.
_CSV_NULLS = [""]  # the reader's default list would also swallow text such as "NA"


def _number(value: Any, what: str) -> float:
    if isinstance(value, np.bool_):
        value = bool(value)
    if not isinstance(value, numbers.Real):
        raise ContractError(f"{what} must be a number, not {type(value).__name__}")
    out = float(value)
    if not math.isfinite(out):
        raise ContractError(f"{what} must be finite, not {out}")
    return out


def _text(value: Any, what: str, empty: bool = False) -> str:
    if not isinstance(value, str) or not (value or empty):
        raise ContractError(f"{what} must be a non-empty string")
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        raise ContractError(f"{what} is not valid Unicode") from None
    return value


def _actions(actions: Sequence[str]) -> tuple[str, ...]:
    if isinstance(actions, str):
        raise ContractError("actions must be a list of names, not one string")
    names = tuple(_text(a, "An action name") for a in actions)
    if not 2 <= len(names) <= MAX_ACTIONS:
        raise ContractError(f"Give 2 to {MAX_ACTIONS} actions, not {len(names)}")
    if len(set(names)) != len(names):
        raise ContractError("Action names must be unique")
    return names


# -------------------------------------------------------------------------------- exploration


@dataclass(frozen=True)
class Choice:
    action: str
    propensity: float  # log exactly this number
    probabilities: dict[str, float]


class Explorer:
    """Chooses an action at random and reports the exact probability it was drawn with.

    `floor` is the lowest probability any allowed action can have. The strategy's probabilities
    are mixed with it (p = floor + (1 - n * floor) * base), so the floor is exact and there is no
    clipping or renormalising after the fact.

    Create one per process, after any fork, so workers do not share a random stream.
    """

    def __init__(
        self,
        actions: Sequence[str],
        *,
        strategy: Literal["epsilon_greedy", "softmax"] = "epsilon_greedy",
        epsilon: float = 0.1,
        temperature: float = 1.0,
        floor: float | None = None,
        seed: int | None = None,
    ):
        self.actions = _actions(actions)
        count = len(self.actions)
        if strategy not in ("epsilon_greedy", "softmax"):
            raise ContractError("strategy must be 'epsilon_greedy' or 'softmax'")
        self.strategy = strategy
        self.epsilon = _number(epsilon, "epsilon")
        if not 0 <= self.epsilon <= 1:
            raise ContractError("epsilon must be between 0 and 1")
        self.temperature = _number(temperature, "temperature")
        if self.temperature <= 0:
            raise ContractError("temperature must be above 0")
        self.floor = min(0.01, 0.5 / count) if floor is None else _number(floor, "floor")
        if not 0 < self.floor <= 1 / count:
            raise ContractError(
                f"floor must be above 0 and at most 1/{count}, or some actions could never happen"
            )
        self._rng = np.random.default_rng(seed)
        self._lock = threading.Lock()

    def _vector(self, scores: Scores) -> npt.NDArray[np.float64]:
        if isinstance(scores, Mapping):
            if set(scores) != set(self.actions):
                raise ContractError("scores must have exactly one entry per action")
            values: Any = [scores[a] for a in self.actions]
        else:
            values = scores
        try:
            out = np.asarray(values, dtype=np.float64)
        except (TypeError, ValueError):
            raise ContractError("scores must be numbers") from None
        if out.shape != (len(self.actions),):
            raise ContractError(f"Need {len(self.actions)} scores, one per action")
        if not np.isfinite(out).all():
            raise ContractError("scores must be finite (found NaN or infinity)")
        return out

    def _distribution(
        self, scores: Scores, allowed: Sequence[str] | None
    ) -> npt.NDArray[np.float64]:
        values = self._vector(scores)
        mask = np.ones(len(self.actions), dtype=bool)
        if allowed is not None:
            possible = set(allowed)  # once: a generator gives its items a single time
            unknown = possible - set(self.actions)
            if unknown:
                raise ContractError(f"Unknown allowed actions: {sorted(unknown)[:5]}")
            mask = np.array([a in possible for a in self.actions])
            if not mask.any():
                raise ContractError("No action is allowed")
        kept = values[mask]
        if self.strategy == "softmax":
            with np.errstate(over="ignore", under="ignore"):
                base = np.exp((kept - kept.max()) / self.temperature)
            base /= base.sum()
        else:
            best = kept == kept.max()  # ties share the greedy mass equally
            base = self.epsilon / len(kept) + (1 - self.epsilon) * best / best.sum()
        out = np.zeros(len(self.actions))
        out[mask] = self.floor + max(0.0, 1 - len(kept) * self.floor) * base
        out /= out.sum()  # removes rounding only; the draw below uses this same array
        return out

    def probabilities(
        self, scores: Scores, *, allowed: Sequence[str] | None = None
    ) -> dict[str, float]:
        """The probability of every action, without drawing one."""
        return dict(zip(self.actions, self._distribution(scores, allowed).tolist(), strict=True))

    def choose(self, scores: Scores, *, allowed: Sequence[str] | None = None) -> Choice:
        """Draw one action. `allowed` limits the choice, for example to items in stock.

        Apply business rules through `allowed`. Changing the action afterwards makes the logged
        probability false.
        """
        p = self._distribution(scores, allowed)
        cumulative = np.cumsum(p)
        with self._lock:
            draw = self._rng.random()
        # side="right" skips zero-width (not allowed) actions.
        index = int(np.searchsorted(cumulative, draw * cumulative[-1], side="right"))
        if index >= len(p):  # pragma: no cover - rounding at the very top of the range
            index = int(np.flatnonzero(p)[-1])
        return Choice(
            self.actions[index],
            float(p[index]),
            dict(zip(self.actions, p.tolist(), strict=True)),
        )


# ----------------------------------------------------------------------------------- logging


@dataclass(frozen=True)
class ExportReport:
    path: Path
    rows: int  # decisions written
    immature: int  # left out: younger than the window
    dropped_missing: int  # left out: an outcome never arrived and missing="drop"
    filled: dict[str, int]  # per metric, outcomes replaced by the fill value
    late: int  # outcome values ignored because they arrived after the window
    duplicate_outcomes: int  # repeated outcome values resolved by the duplicates rule
    duplicate_decisions: int  # identical decision records written twice
    orphaned: int  # outcome records for a decision id that was never logged
    incomplete_lines: tuple[str, ...]  # "file line n": cut off mid-write, could not be recovered
    ignored_metrics: dict[str, int]  # outcome names that were logged but not exported


@dataclass
class _Segment:
    fd: int
    pid: int


class DecisionLogger:
    """Append-only JSON-lines logs in a folder, safe for threads and several processes.

    Every logger writes its own files, so processes never interleave and a line cut off by a crash
    is always the last line of its file. Data reaches the operating system before the call returns,
    which survives a killed process; pass `fsync=True` to also survive power loss (much slower).
    """

    def __init__(self, directory: str | Path, *, fsync: bool = False):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self._fsync = fsync
        self._lock = threading.Lock()
        self._segments: dict[str, _Segment] = {}
        self._started = 0  # nanoseconds, in the name of the newest file

    def __enter__(self) -> DecisionLogger:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        with self._lock:
            for kind in list(self._segments):
                self._drop(kind)

    def _drop(self, kind: str) -> None:
        segment = self._segments.pop(kind, None)
        if segment:
            os.close(segment.fd)

    def _append(self, kind: str, record: dict[str, Any]) -> None:
        line = json.dumps(record, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        data = memoryview((line + "\n").encode("utf-8"))
        with self._lock:
            segment = self._segments.get(kind)
            if segment and segment.pid != os.getpid():  # forked: never share the parent's file
                self._drop(kind)
                segment = None
            if segment is None:
                # Names sort in the order of writing, even if the clock stands still or goes back.
                self._started = max(time.time_ns(), self._started + 1)
                name = f"{kind}-{self._started:020d}-{os.getpid()}-{uuid.uuid4().hex[:8]}.jsonl"
                flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_APPEND
                flags |= getattr(os, "O_BINARY", 0)
                fd = os.open(self.directory / name, flags, 0o600)
                segment = self._segments[kind] = _Segment(fd, os.getpid())
            try:
                while data:
                    data = data[os.write(segment.fd, data) :]
                if self._fsync:
                    os.fsync(segment.fd)
            except BaseException:
                # The file may now end in half a line. Writing after it would ruin the next
                # record too, so start a new file next time.
                self._drop(kind)
                raise

    def log_decision(
        self,
        action: str,
        propensity: float,
        features: Mapping[str, Value] | None = None,
        *,
        unit: str | None = None,
        decision_id: str | None = None,
        at: float | None = None,
    ) -> str:
        """Record a decision and return its id, which `log_outcome` needs.

        `features` must hold what was known before the action was chosen, never anything that
        happened afterwards. `unit` is the user (or account) when one has many decisions.
        """
        p = _number(propensity, "propensity")
        if not 0 < p <= 1:
            raise ContractError("propensity must be in (0, 1]: log the probability actually used")
        clean: dict[str, Value] = {}
        for name, value in (features or {}).items():
            _text(name, "A feature name")
            if isinstance(value, str):
                clean[name] = _text(value, f"Feature '{name}'", empty=True)
            else:
                clean[name] = _number(value, f"Feature '{name}'")
        identifier = uuid.uuid4().hex if decision_id is None else _text(decision_id, "decision_id")
        record: dict[str, Any] = {
            "id": identifier,
            "at": time.time() if at is None else _number(at, "at"),
            "action": _text(action, "action"),
            "p": p,
            "x": clean,
        }
        if unit is not None:
            record["unit"] = _text(unit, "unit")
        self._append("decisions", record)
        return identifier

    def log_outcome(
        self, decision_id: str, outcomes: Mapping[str, float], *, at: float | None = None
    ) -> None:
        """Record what happened. Metrics may arrive one at a time and in any process."""
        if not outcomes:
            raise ContractError("outcomes is empty")
        values = {
            _text(k, "A metric name"): _number(v, f"Outcome '{k}'") for k, v in outcomes.items()
        }
        self._append(
            "outcomes",
            {
                "id": _text(decision_id, "decision_id"),
                "at": time.time() if at is None else _number(at, "at"),
                "y": values,
            },
        )

    def _records(self, kind: str, torn: list[str]) -> Iterator[dict[str, Any]]:
        body = "x" if kind == "decisions" else "y"
        for path in sorted(self.directory.glob(f"{kind}-*.jsonl")):
            with path.open("rb") as handle:
                for number, raw in enumerate(handle, 1):
                    complete = raw.endswith(b"\n")
                    try:
                        # JavaScript writes 1.0 as 1, and a very large one would not fit a column.
                        record = json.loads(raw.decode("utf-8"), parse_int=float)
                        float(record["at"])
                        if not isinstance(record["id"], str) or not isinstance(record[body], dict):
                            raise ValueError("wrong types")
                        if kind == "decisions":
                            float(record["p"])
                            str(record["action"])
                    except (ValueError, KeyError, TypeError):
                        if complete:
                            raise ContractError(
                                f"{path.name} line {number} is damaged. A crash cannot do this, "
                                "so check the disk, then repair or remove that line."
                            ) from None
                        log.warning("%s line %d was cut off mid-write; skipped", path.name, number)
                        torn.append(f"{path.name} line {number}")
                        continue
                    yield record

    def export(
        self,
        path: str | Path,
        *,
        metrics: Sequence[str],
        window: float | None,
        missing: Literal["error", "drop"] | Mapping[str, float],
        duplicates: Literal["error", "first", "last", "max", "sum"] = "error",
        unit_column: str = "user_id",
        now: float | None = None,
    ) -> ExportReport:
        """Join decisions with outcomes into a decision log (.csv or .parquet).

        window: seconds an outcome has to arrive. Younger decisions are left out, even if they
            already have an outcome (keeping only the quick ones would flatter the result), and
            outcomes arriving later than this are ignored. None means no time limit.
        missing: "error" refuses a missing metric. "drop" omits incomplete mature decisions
            only when every action has the same fraction missing, overall and by metric.
            Equal rates can still hide selective losses. Fill with e.g. {"converted": 0}
            only when silence means the event did not happen.
        duplicates: several values for one decision and metric. Identical values count once except
            with "sum"; "error" refuses conflicting ones.
        """
        target = Path(path)
        suffix = target.suffix.lower()
        if suffix not in (".csv", ".parquet"):
            raise ContractError("Export to a .csv or .parquet file")
        if isinstance(metrics, str):
            raise ContractError("metrics must be a list of names")
        names = [_text(m, "A metric name") for m in metrics]
        if not names or len(set(names)) != len(names):
            raise ContractError("Give at least one metric, each once")
        if window is not None and _number(window, "window") < 0:
            raise ContractError("window cannot be negative")
        fill: dict[str, float] = {}
        if isinstance(missing, Mapping):
            unknown = set(missing) - set(names)
            if unknown:
                raise ContractError(f"missing has values for unknown metrics: {sorted(unknown)}")
            fill = {k: _number(v, f"Fill value for '{k}'") for k, v in missing.items()}
        elif missing not in ("error", "drop"):
            raise ContractError("missing must be 'error', 'drop' or a mapping of fill values")
        if duplicates not in ("error", "first", "last", "max", "sum"):
            raise ContractError("duplicates must be 'error', 'first', 'last', 'max' or 'sum'")
        clock = time.time() if now is None else _number(now, "now")

        torn: list[str] = []
        decisions: dict[str, dict[str, Any]] = {}
        repeated = 0
        for record in self._records("decisions", torn):
            previous = decisions.get(record["id"])
            if previous is None:
                decisions[record["id"]] = record
                continue
            same = all(previous.get(k) == record.get(k) for k in ("action", "p", "x", "unit"))
            if not same:
                raise ContractError(f"Decision id {record['id']!r} was logged twice, differently")
            repeated += 1
        if not decisions:
            raise ContractError(f"No decisions logged in {self.directory}")

        found: dict[tuple[str, str], list[tuple[float, float]]] = {}
        orphaned = late = 0
        ignored: dict[str, int] = {}
        for record in self._records("outcomes", torn):
            decision = decisions.get(record["id"])
            if decision is None:
                orphaned += 1
                continue
            for metric, value in record["y"].items():
                if metric not in names:
                    ignored[metric] = ignored.get(metric, 0) + 1
                    continue
                if window is not None and record["at"] - decision["at"] > window:
                    late += 1
                else:
                    found.setdefault((record["id"], metric), []).append((record["at"], value))

        # Every process writes its own file. Reading them one after another is not time order, and
        # the check for a faded gain relies on the order of the rows.
        mature = sorted(
            (d for d in decisions.values() if window is None or clock - d["at"] >= float(window)),
            key=lambda d: float(d["at"]),
        )
        rows: list[dict[str, Any]] = []
        outcomes: list[list[float]] = []
        filled = dict.fromkeys(names, 0)
        absent: dict[str, Counter[str]] = {}
        dropped = extra = 0
        for decision in mature:
            values: list[float] = []
            used_fill: list[str] = []
            for metric in names:
                seen = found.get((decision["id"], metric))
                if seen:
                    extra += len(seen) - 1
                    values.append(_resolve(seen, duplicates, decision["id"], metric))
                elif metric in fill:
                    used_fill.append(metric)
                    values.append(fill[metric])
                elif missing == "drop":
                    absent.setdefault(metric, Counter())[decision["action"]] += 1
                else:
                    raise ContractError(
                        f"Decision {decision['id']!r} has no '{metric}' outcome. Wait for it, set "
                        "a longer window, or supply a fill value if silence has a known meaning."
                    )
            if len(values) < len(names):
                dropped += 1
                continue
            for metric in used_fill:
                filled[metric] += 1
            rows.append(decision)
            outcomes.append(values)
        if not rows:
            raise ContractError(
                "No decisions left to export: all are younger than the window or lack outcomes"
            )

        if dropped:
            counts = Counter(d["action"] for d in mature)
            lost = counts - Counter(d["action"] for d in rows)
            for missing_by_action in (lost, *absent.values()):
                total = missing_by_action.total()
                for action, n in counts.items():
                    if missing_by_action[action] * len(mature) != total * n:
                        raise ContractError(
                            "Missing outcome rates differ by action. Dropping decisions can bias "
                            "the result. Recover missing outcomes before exporting."
                        )
            log.warning(
                "Dropped %d of %d mature decisions. Equal missing outcome rates by action "
                "can still hide selective losses.",
                dropped,
                len(mature),
            )
        if ignored:  # a misspelt name would otherwise be replaced by the fill value unnoticed
            log.warning("Outcomes logged but not exported: %s", ", ".join(sorted(ignored)))
        _write(target, _log_table(rows, outcomes, names, unit_column, suffix == ".csv"))
        return ExportReport(
            target,
            len(rows),
            len(decisions) - len(mature),
            dropped,
            filled,
            late,
            extra,
            repeated,
            orphaned,
            tuple(torn),
            ignored,
        )


def _resolve(seen: list[tuple[float, float]], rule: str, identifier: str, metric: str) -> float:
    values = [v for _, v in sorted(seen, key=lambda item: item[0])]
    if rule == "sum":
        return math.fsum(values)
    if rule == "max":
        return max(values)
    if rule == "first":
        return values[0]
    if rule == "error" and len(set(values)) > 1:
        raise ContractError(
            f"Decision {identifier!r} has different values for '{metric}': choose "
            "duplicates='first', 'last', 'max' or 'sum'"
        )
    return values[-1]


def _as_read_from_csv(column: pa.Array) -> pa.DataType:
    """The type write_candidate would infer for this column after CSV."""
    buffer = io.BytesIO()
    pacsv.write_csv(pa.table({"c": column}), buffer)
    buffer.seek(0)
    options = pacsv.ConvertOptions(strings_can_be_null=True, null_values=_CSV_NULLS)
    return pacsv.read_csv(buffer, convert_options=options).schema.field("c").type


def _log_table(
    rows: list[dict[str, Any]],
    outcomes: list[list[float]],
    metrics: list[str],
    unit_column: str,
    csv: bool,
) -> pa.Table:
    features = list(rows[0]["x"])
    has_unit = "unit" in rows[0]
    header = ["decision_id", "action", "propensity", *([unit_column] if has_unit else [])]
    header += [*features, *metrics]
    if len(set(header)) != len(header):
        raise ContractError(f"Column names collide: {sorted(header)}")
    for row in rows:
        if set(row["x"]) != set(features):
            raise ContractError(
                f"Decision {row['id']!r} was logged with features {sorted(row['x'])}, others with "
                f"{sorted(features)}. Log the same features every time."
            )
        if ("unit" in row) != has_unit:
            raise ContractError("Give `unit` for every decision or for none")

    def text(name: str, values: list[str]) -> pa.Array:
        if csv:
            _refuse_unsafe(name, values)
        return pa.array(values, pa.string())

    columns: dict[str, pa.Array] = {
        "decision_id": text("decision_id", [r["id"] for r in rows]),
        "action": text("action", [r["action"] for r in rows]),
        "propensity": pa.array([r["p"] for r in rows], pa.float64()),
    }
    if has_unit:
        columns[unit_column] = text(unit_column, [r["unit"] for r in rows])
    for name in features:
        values = [r["x"][name] for r in rows]
        kinds = {isinstance(v, str) for v in values}
        if len(kinds) > 1:
            raise ContractError(f"Feature '{name}' is sometimes text and sometimes a number")
        if True not in kinds:
            columns[name] = pa.array(values, pa.float64())
            continue
        columns[name] = text(name, values)
        if csv and not pa.types.is_string(_as_read_from_csv(columns[name])):
            raise ContractError(
                f"Text feature '{name}' holds only values such as {values[0]!r}, which a CSV "
                "reader turns into numbers or dates. The new model would see different inputs. "
                "Export .parquet."
            )
    for j, name in enumerate(metrics):
        columns[name] = pa.array([o[j] for o in outcomes], pa.float64())
    return pa.table(columns)


def _refuse_unsafe(name: str, values: Iterable[str | None]) -> None:
    """Text that starts with one of these runs as a formula when a spreadsheet opens the file."""
    formula = ("=", "+", "-", "@", "\t")
    for v in values:
        if v is None or v in _CSV_NULLS or "\n" in v or "\r" in v or v.startswith(formula):
            raise ContractError(
                f"Column '{name}' contains {v!r}, which CSV cannot hold safely. Export .parquet."
            )


def _umask() -> int:
    current = os.umask(0o077)  # there is no way to read it without setting it
    os.umask(current)
    return current


def _write(path: Path, table: pa.Table) -> None:
    """Write beside the target then rename, so readers never see half a file."""
    if path.suffix.lower() != ".parquet":
        _refuse_unsafe("(column names)", table.column_names)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, name = tempfile.mkstemp(dir=path.parent, prefix=".tmp-", suffix=path.suffix)
    os.close(handle)
    temporary = Path(name)
    try:
        if path.suffix.lower() == ".parquet":
            pq.write_table(table, temporary)
        else:
            pacsv.write_csv(table, temporary)
        temporary.chmod(0o666 & ~_umask())  # mkstemp makes it private; others must read it
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


# ---------------------------------------------------------------------------------- candidate


def write_candidate(
    log_path: str | Path,
    out_path: str | Path,
    actions: Sequence[str],
    probabilities: Callable[[dict[str, Any]], Scores],
    *,
    features: Sequence[str],
    id_column: str = "decision_id",
) -> int:
    """Ask the new model about every logged decision, in the log's order.

    `probabilities(features)` returns how likely the new model is to take each action: a mapping
    (unnamed actions get 0) or a sequence in `actions` order. For a model that always picks one
    action, return {that_action: 1.0}. For one that explores, `Explorer.probabilities` fits.
    """
    source, target = Path(log_path), Path(out_path)
    names = _actions(actions)
    wanted = list(dict.fromkeys([id_column, *features]))
    for path in (source, target):
        if path.suffix.lower() not in (".csv", ".parquet"):
            raise ContractError(f"{path.name}: use a .csv or .parquet file")
    try:
        if source.suffix.lower() == ".parquet":
            present = pq.read_schema(source).names
        else:
            with pacsv.open_csv(source) as reader:
                present = reader.schema.names
        missing = [c for c in wanted if c not in present]
        if missing:
            raise ContractError(f"Decision log is missing columns: {', '.join(missing)}")
        read = wanted + (["action"] if "action" in present and "action" not in wanted else [])
        if source.suffix.lower() == ".parquet":
            table = pq.read_table(source, columns=read)
        else:
            options = pacsv.ConvertOptions(
                column_types={id_column: pa.string(), "action": pa.string()},
                include_columns=read,
                strings_can_be_null=True,
                null_values=_CSV_NULLS,
            )
            table = pacsv.read_csv(source, convert_options=options)
    except (pa.ArrowException, OSError) as exc:
        raise ContractError(f"Cannot read {source.name}: {exc}") from exc
    if "action" in table.column_names:
        unknown = sorted({str(a) for a in table["action"].unique().to_pylist()} - set(names))
        if unknown:
            raise ContractError(f"The log contains actions not in `actions`: {unknown[:5]}")

    out = np.zeros((table.num_rows, len(names)))
    position = {a: i for i, a in enumerate(names)}
    row = 0
    for batch in table.select(list(features) or [id_column]).to_batches(max_chunksize=4096):
        for record in batch.to_pylist():
            result = probabilities({f: record[f] for f in features})
            if isinstance(result, Mapping):
                unknown = sorted(set(result) - set(position))
                if unknown:
                    raise ContractError(f"Row {row + 1}: unknown actions {unknown[:5]}")
                for action, value in result.items():
                    out[row, position[action]] = _number(value, f"Row {row + 1} probability")
            else:
                values = np.asarray(result, dtype=np.float64)
                if values.shape != (len(names),):
                    raise ContractError(f"Row {row + 1}: need {len(names)} probabilities")
                out[row] = values
            bad = not np.isfinite(out[row]).all() or (out[row] < 0).any()
            if bad or abs(out[row].sum() - 1) > 1e-6:
                raise ContractError(
                    f"Row {row + 1}: probabilities must be non-negative and sum to 1 "
                    "(scores are not probabilities; see Explorer.probabilities)"
                )
            row += 1
    ids = table[id_column].cast(pa.string())
    if target.suffix.lower() == ".csv":
        _refuse_unsafe(id_column, ids.to_pylist())
    _write(
        target,
        pa.table(
            {
                id_column: ids,
                **{f"p_{a}": out[:, j] for j, a in enumerate(names)},
            }
        ),
    )
    return int(table.num_rows)


# ------------------------------------------------------------------------------------ rollout


def assign(unit_id: str, salt: str, share: float) -> Arm:
    """Stable arm for a unit. Raising `share` only ever moves units from control to candidate.

    Use one salt per rollout, so the same users are not always the guinea pigs.
    """
    share = _number(share, "share")
    if not 0 <= share <= 1:
        raise ContractError("share must be between 0 and 1")
    key = json.dumps([_text(salt, "salt"), _text(unit_id, "unit_id")]).encode()
    digest = hashlib.blake2b(key, digest_size=8, person=b"hs-assign").digest()
    # 53 bits, so the position is an exact float in [0, 1).
    position = (int.from_bytes(digest, "big") >> 11) / 2.0**53
    return "candidate" if position < share else "control"


class ReportError(ContractError):
    """The server could not be reached or refused. Nothing secret is in the message."""

    def __init__(self, message: str, status: int | None = None):
        super().__init__(message)
        self.status = status


@dataclass(frozen=True)
class FlushResult:
    state: str
    stage: int
    traffic_share: float
    decision: str | None  # hold | advance | rollback | complete
    sent_candidate: int
    sent_control: int
    pending: int  # units still inside their window
    discarded: int  # units dropped: the stage or state changed, or the server refused their sums


LARGEST_TOTAL = 1e50  # its square must still be a finite number


@dataclass
class _Unit:
    arm: Arm
    since: float
    totals: dict[str, float] = field(default_factory=dict)
    decisions: int = 1
    reported: int = 0
    incomplete: bool = False
    switched: bool = False


@dataclass(frozen=True)
class _Increment:
    body: bytes  # resent byte for byte, so a retry can never count twice
    candidate: int
    control: int


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *_: Any, **__: Any) -> None:
        return None  # a redirect could carry the access key to another host


class Connection:
    """Requests to one Hindsight server, which never leak the access key."""

    def __init__(
        self,
        base_url: str,
        *,
        key: str | None = None,
        timeout: float = 10.0,
        retries: int = 3,
        backoff: float = 0.5,
        allow_http: bool = False,
    ):
        parts = urlsplit(base_url)
        if parts.scheme not in ("http", "https") or not parts.hostname or parts.username:
            raise ContractError("base_url must look like https://host[:port]")
        local = parts.hostname in ("127.0.0.1", "localhost", "::1")
        if key is not None and (not key or not all("!" <= c <= "~" for c in key)):
            raise ContractError("The access key has spaces, line breaks or non-ASCII characters")
        if key and parts.scheme == "http" and not local and not allow_http:
            raise ContractError(
                "Refusing to send the access key over plain http; use https or allow_http=True"
            )
        self.timeout = _number(timeout, "timeout")
        if self.timeout <= 0 or retries < 0 or backoff < 0:
            raise ContractError("retries and backoff must be >= 0, and timeout > 0")
        self.retries, self.backoff = retries, backoff
        self._key, self._base = key, base_url.rstrip("/")
        handlers: list[urllib.request.BaseHandler] = [_NoRedirect()]
        if local:  # never hand the key to a system proxy on the way to this machine
            handlers.append(urllib.request.ProxyHandler({}))
        self._opener = urllib.request.build_opener(*handlers)

    def rollout_url(self, rollout_id: str) -> str:
        return f"{self._base}/api/rollouts/{quote(_text(rollout_id, 'id'), safe='')}"

    def _scrub(self, message: str) -> str:
        if self._key:
            for secret in (self._key, self._key.rsplit("_", 1)[-1]):
                if len(secret) >= 4:
                    message = message.replace(secret, "***")
        return message

    def request(self, url: str, body: bytes | None = None) -> dict[str, Any]:
        problem, status = "", None
        for attempt in range(self.retries + 1):
            if attempt:
                time.sleep(self.backoff * 2 ** (attempt - 1))
            request = urllib.request.Request(url, data=body)  # noqa: S310 - scheme checked
            request.add_header("Content-Type", "application/json")
            if self._key:
                request.add_unredirected_header("Authorization", f"Bearer {self._key}")
            try:
                with self._opener.open(request, timeout=self.timeout) as response:
                    result = json.loads(response.read())
                if not isinstance(result, dict):
                    raise ValueError("not a JSON object")
                return result
            except urllib.error.HTTPError as exc:
                status = exc.code
                try:
                    detail = str(json.loads(exc.read(4000))["detail"])[:300]
                except (ValueError, KeyError, TypeError, OSError, http.client.HTTPException):
                    detail = str(exc.reason)
                problem = f"the server answered {status}: {detail}"
                if status not in (408, 425, 429) and status < 500:
                    break  # asking again would get the same answer
            except (OSError, ValueError, http.client.HTTPException) as exc:
                status = None
                problem = f"{type(exc).__name__}: {getattr(exc, 'reason', exc)}"
        raise ReportError(self._scrub(f"Rollout request failed, {problem}"), status) from None


def _report_stage(view: Mapping[str, Any]) -> int | None:
    """The stage that wants results now, if any. Servers before 2.2 do not say."""
    now = view.get("report_stage", view["stage"] if view["state"] == "running" else None)
    return None if now is None else int(now)


class RolloutReporter:
    """Adds up what each unit did in each arm and posts it to a running rollout.

    A unit is one independent thing, normally a user. Each is reported once, `window` seconds
    after it was first exposed. Keep a single reporter per rollout: two would count shared users
    twice. Units still waiting when the stage changes are discarded, because they were split at the
    old share. State is held in memory; after a restart, pending units are lost.

    It goes on after a rollout that keeps a holdback. Then each unit counts once per period.

    On servers advertising decision_counts, call expose once per decision and add once
    per result with every metric, including known zeros. A missing result, a partial or
    excess report, or a change of arm leaves a gap in coverage. Counts cannot distinguish
    a duplicate result from a different missing one, so deduplicate upstream.
    """

    def __init__(
        self,
        base_url: str,
        rollout_id: str,
        metrics: Sequence[str],
        *,
        window: float,
        key: str | None = None,
        timeout: float = 10.0,
        retries: int = 3,
        backoff: float = 0.5,
        allow_http: bool = False,
    ):
        if isinstance(metrics, str) or not metrics or len(set(metrics)) != len(metrics):
            raise ContractError("metrics must list the rollout's metric names, each once")
        self.metrics = tuple(_text(m, "A metric name") for m in metrics)
        self.window = _number(window, "window")
        if self.window < 0:
            raise ContractError("window must be >= 0")
        self._server = Connection(
            base_url,
            key=key,
            timeout=timeout,
            retries=retries,
            backoff=backoff,
            allow_http=allow_http,
        )
        self._url = self._server.rollout_url(rollout_id)
        self._lock = threading.Lock()  # guards the units; never held during network calls
        self._flushing = threading.Lock()
        self._pending: dict[str, _Unit] = {}
        self._sent: set[str] = set()
        self._outbox: _Increment | None = None
        self._stage: int | None = None
        self._period: int | None = None
        self._discarded = 0  # not yet reported by a flush
        self.ignored = 0  # records for units already reported, discarded or never exposed

    def __repr__(self) -> str:
        return f"RolloutReporter({self._url!r}, metrics={self.metrics})"

    def expose(self, unit_id: str, arm: Arm) -> None:
        """Register each routed decision before its outcome, including repeated users."""
        if arm not in ("candidate", "control"):
            raise ContractError("arm must be 'candidate' or 'control'")
        _text(unit_id, "unit_id")
        with self._lock:
            if unit_id in self._sent:
                self.ignored += 1
                return
            unit = self._pending.get(unit_id)
            if unit is None:
                self._pending[unit_id] = _Unit(arm, time.monotonic())
            else:
                unit.decisions += 1
                if unit.arm != arm:
                    unit.switched = True
                    self.ignored += 1

    def add(self, unit_id: str, outcomes: Mapping[str, float]) -> None:
        """Supply all metrics for one exposed decision. Older servers use totals alone."""
        unknown = set(outcomes) - set(self.metrics)
        if unknown:
            raise ContractError(f"Unknown metrics: {sorted(unknown)}")
        values = {k: _number(v, f"Outcome '{k}'") for k, v in outcomes.items()}
        with self._lock:
            unit = self._pending.get(unit_id)
            if unit is None:
                self.ignored += 1
                return
            sums = {k: unit.totals.get(k, 0.0) + v for k, v in values.items()}
            # Refused here, because a whole batch of units would fail together at the server.
            if any(abs(v) > LARGEST_TOTAL for v in sums.values()):
                raise ContractError(f"A unit's total may be at most {LARGEST_TOTAL:g}")
            unit.totals.update(sums)
            if len(values) != len(self.metrics) or unit.reported >= unit.decisions:
                unit.incomplete = True
            else:
                unit.reported += 1

    def _discard(self) -> int:
        with self._lock:
            count = len(self._pending)
            self._sent.update(self._pending)
            self._pending.clear()
        if self._outbox:  # if it did arrive the server has it; if not, it is for an old stage
            count += self._outbox.candidate + self._outbox.control
            self._outbox = None
        return count

    def _renew(self, view: Mapping[str, Any]) -> None:
        """After the rollout, a new period counts every unit afresh."""
        period = view.get("period") if view.get("watching") else None
        if period is not None and period != self._period:
            with self._lock:
                self._sent.clear()
            self._period = period

    def _take(self, order: list[str], stage: int, decision_counts: bool) -> _Increment | None:
        cutoff = time.monotonic() - self.window
        with self._lock:
            ready = {
                k: u
                for k, u in self._pending.items()
                if u.since <= cutoff or (u.switched and not decision_counts)
            }
            for unit_id in ready:
                del self._pending[unit_id]
            self._sent.update(ready)
        if not decision_counts:
            ready = {k: u for k, u in ready.items() if not u.switched}
        if not ready:
            return None
        # `stage` lets the server refuse data gathered before an advance it has not told us about.
        payload: dict[str, Any] = {"key": uuid.uuid4().hex, "stage": stage}
        counts = {}
        for arm in ("candidate", "control"):
            units = [u for u in ready.values() if u.arm == arm]
            values = [[u.totals.get(m, 0.0) for u in units] for m in order]
            counts[arm] = len(units)
            payload[arm] = {
                "count": len(units),
                "total": [math.fsum(v) for v in values],
                "total_squares": [math.fsum(x * x for x in v) for v in values],
            }
            if decision_counts:
                payload[arm].update(
                    assigned=len(units),
                    decisions=sum(u.decisions for u in units),
                    decision_squares=sum(u.decisions**2 for u in units),
                    decision_products=[
                        math.fsum(u.decisions * x for u, x in zip(units, v, strict=True))
                        for v in values
                    ],
                    reported=sum(u.reported for u in units if not u.incomplete and not u.switched),
                )
        body = json.dumps(payload, allow_nan=False).encode()
        return _Increment(body, counts["candidate"], counts["control"])

    def flush(self) -> FlushResult:
        """Send units whose window has closed. Safe to call again after any failure.

        Call once at start-up too, so that a later stage change is noticed.
        """
        with self._flushing:
            view = self._server.request(self._url)
            try:
                state, stage = str(view["state"]), int(view["stage"])
                order = [str(m["name"]) for m in view["metrics"]]
                share, now = float(view["traffic_share"]), _report_stage(view)
            except (KeyError, TypeError, ValueError):
                raise ReportError("The server's rollout description is not understood") from None
            if set(order) != set(self.metrics):
                raise ContractError(f"The rollout measures {order}, not {list(self.metrics)}")
            if now is None or (self._stage is not None and now != self._stage):
                self._discarded += self._discard()
            self._stage = stage = stage if now is None else now
            self._renew(view)
            sent = [0, 0]
            fresh = False
            while now == stage:
                if self._outbox is None:
                    if fresh:
                        break
                    self._outbox = self._take(order, stage, view.get("decision_counts") is True)
                    fresh = True
                    if self._outbox is None:
                        break
                try:
                    view = {
                        **view,
                        **self._server.request(f"{self._url}/observations", self._outbox.body),
                    }
                except ReportError as exc:
                    if exc.status == 409:  # the rollout closed or moved on; this cannot be sent
                        self._discarded += self._discard()  # reported by the next flush
                    elif exc.status in (400, 413, 422):  # never accepted, and must not block others
                        self._discarded += self._outbox.candidate + self._outbox.control
                        self._outbox = None
                    raise
                sent[0] += self._outbox.candidate
                sent[1] += self._outbox.control
                self._outbox = None
                state, now = str(view.get("state", state)), _report_stage(view)
                self._renew(view)
            decision = view.get("decision")
            with self._lock:
                pending = len(self._pending)
            discarded, self._discarded = self._discarded, 0
            return FlushResult(
                state,
                stage,
                float(view.get("traffic_share", share)),
                decision.get("action") if isinstance(decision, dict) else None,
                sent[0],
                sent[1],
                pending,
                discarded,
            )
