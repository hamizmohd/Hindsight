"""Number choices such as prices or bids, judged by kernel smoothing.

A logged decision counts towards the candidate as far as its value is close to the candidate's:
`w = K_h(action - chosen) / density`. Two things keep this honest:

* Near the edge of the range part of the kernel falls outside, so a boundary kernel (local linear)
  is used: it still integrates to 1 and has no first-order bias. It can give small negative weights.
* The bandwidth h depends only on the spread of the logged values and their number, never on an
  outcome. It shrinks as n^(-1/4), faster than the error-minimising n^(-1/5), so that smoothing
  bias shrinks faster than the interval. The answer must also survive h / 2 and 2 h.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Iterator
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pyarrow as pa
import pyarrow.compute as pc

from .config import ReleasePolicy
from .data import MAX_ROWS, Float, Hash, _columns_of, _read, _slices
from .errors import ContractError
from .gate import Check, _outcome
from .weighted import (
    Accumulator,
    Result,
    UniqueIds,
    first_true,
    judge,
    numeric,
    require_no_segments,
    require_text,
    unit_hashes,
)

ROWS = 16_384
BANDWIDTH_SCALE = 1.5
FACTORS = (1.0, 0.5, 2.0)
EDGE = 0.1  # of a bandwidth
ASSUMPTION = (
    "outcomes change smoothly with the chosen value, so nearby values behave alike (a jump, such "
    "as 9.99 against 10.00, is blurred away); and the logged densities are the true ones, with "
    "values near each of the candidate's choices possible for that request."
)


@dataclass(frozen=True)
class NumberBatch:
    action: Float  # n: the logged value
    density: Float  # n: probability density of that value under the logging policy
    chosen: Float  # n: the candidate's value
    outcomes: Float  # n x metrics
    unit: Hash


def bandwidth_for(spread: float, n: int) -> float:
    return float(BANDWIDTH_SCALE * spread * n**-0.25)


class Spread:
    """The smaller of the standard deviation and the scaled interquartile range.

    One mistyped price, or a long tail, would otherwise widen the bandwidth until it blurs away the
    very difference that is being judged. Quartiles come from an evenly thinned sample.
    """

    LIMIT = 1 << 20

    def __init__(self) -> None:
        self.n, self.mean, self.squares = 0, 0.0, 0.0
        self._kept: list[Float] = []
        self._held, self._stride = 0, 1

    def add(self, values: Float) -> None:
        first = -self.n % self._stride
        total, mean = self.n + len(values), float(values.mean())
        delta = mean - self.mean
        self.squares += float(((values - mean) ** 2).sum())
        self.squares += delta**2 * self.n * len(values) / total
        self.mean += delta * len(values) / total
        self.n = total
        self._kept.append(values[first :: self._stride].copy())
        self._held += len(self._kept[-1])
        if self._held > self.LIMIT:
            self._kept = [np.concatenate(self._kept)[::2]]
            self._held, self._stride = len(self._kept[0]), 2 * self._stride

    def value(self) -> float:
        deviation = math.sqrt(self.squares / self.n)
        low, high = np.quantile(np.concatenate(self._kept), [0.25, 0.75])
        middle = float(high - low) / 1.349  # equals the standard deviation of a normal spread
        return min(deviation, middle) if middle > 0 else deviation


def kernel_weights(batch: NumberBatch, h: float, low: float, high: float) -> Float:
    """Boundary-corrected Epanechnikov weights; zero for choices outside [low, high]."""
    inside = _inside(batch.chosen, h, low, high)
    chosen = np.clip(batch.chosen, low, high)
    u = (batch.action - chosen) / h
    a = np.maximum(-1.0, (low - chosen) / h)
    b = np.minimum(1.0, (high - chosen) / h)

    def moment(first: Callable[[Float], Float]) -> Float:
        out: Float = 0.75 * (first(b) - first(a))
        return out

    m0 = moment(lambda t: t - t**3 / 3)
    m1 = moment(lambda t: t**2 / 2 - t**4 / 4)
    m2 = moment(lambda t: t**3 / 3 - t**5 / 5)
    kernel = 0.75 * np.clip(1 - u**2, 0.0, None) * (m2 - m1 * u) / (m0 * m2 - m1**2)
    out: Float = np.where(inside, kernel / h / batch.density, 0.0)
    return out


def _inside(chosen: Float, h: float, low: float, high: float) -> npt.NDArray[np.bool_]:
    # The extreme logged values fall just short of the true edges, so a candidate sitting on an
    # edge is let through (and treated as the edge).
    out: npt.NDArray[np.bool_] = (chosen >= low - EDGE * h) & (chosen <= high + EDGE * h)
    return out


def judge_numbers(
    batches: Iterable[NumberBatch],
    policy: ReleasePolicy,
    *,
    bandwidth: float,
    low: float,
    high: float,
    clustered: bool = False,
    previous_candidates: int = 0,
    same_rules: bool = True,
) -> dict[str, Any]:
    """The verdict from already validated batches (used by files and simulations)."""
    require_no_segments(policy)
    if not (math.isfinite(bandwidth) and bandwidth > 0 and high > low):
        raise ContractError("The logged values need a positive spread to be smoothed over")
    accumulators = [Accumulator(policy) for _ in FACTORS]
    for batch in batches:
        forced = float((~_inside(batch.chosen, bandwidth, low, high)).sum())
        for factor, accumulator in zip(FACTORS, accumulators, strict=True):
            w = kernel_weights(batch, factor * bandwidth, low, high)
            accumulator.add(w[:, None], batch.outcomes[:, None, :], batch.unit, forced=forced)
    main, half, double = (a.finish() for a in accumulators)
    report = judge(
        main,
        policy,
        kind="continuous",
        assumption=ASSUMPTION,
        clustered=clustered,
        previous_candidates=previous_candidates,
        same_rules=same_rules,
        extra_checks=(_stability(policy, main, (half, double), bandwidth),),
    )
    report["diagnostics"]["bandwidth"] = {
        "value": bandwidth,
        "low": low,
        "high": high,
        "estimates": [
            {
                "factor": factor,
                "bandwidth": factor * bandwidth,
                "metrics": [
                    {"name": m.name, "outcome": _outcome(m, e.dr), **asdict(e.dr)}
                    for m, e in zip(policy.metrics, result.estimates.metrics, strict=True)
                ],
            }
            for factor, result in zip((0.5, 1.0, 2.0), (half, main, double), strict=True)
        ],
    }
    return report


def _stability(
    policy: ReleasePolicy, main: Result, others: tuple[Result, Result], bandwidth: float
) -> Check:
    """Would half or double the bandwidth say otherwise?

    The alternatives must agree on the side of each requirement the estimate falls. Asking them to
    repeat the significance too would make the noisier h / 2 decide every approval.
    """
    half, double = (r.estimates.metrics for r in others)
    base = [_outcome(m, e.dr) for m, e in zip(policy.metrics, main.estimates.metrics, strict=True)]
    unstable = []
    if "uncertain" not in base or "fail" in base:
        claimed = "fail" if "fail" in base else "pass"
        for j, metric in enumerate(policy.metrics):
            if base[j] != claimed:
                continue
            for effect in (half[j].dr, double[j].dr):
                above = effect.estimate > metric.min_improvement
                if above != (claimed == "pass"):
                    unstable.append(metric.name)
                    break
    triples = zip(policy.metrics, half, main.estimates.metrics, double, strict=True)
    shown = "; ".join(
        f"{metric.name} " + " / ".join(f"{e.dr.estimate:+.4g}" for e in trio)
        for metric, *trio in triples
    )
    return Check(
        "Bandwidth does not decide",
        not unstable,
        f"Improvement at half, chosen ({bandwidth:.4g}) and double bandwidth: {shown}."
        + (f" The answer changes for: {', '.join(unstable)}." if unstable else ""),
    )


class _Reader:
    def __init__(self, logs: Path, candidate: Path, policy: ReleasePolicy):
        c = policy.columns
        self.logs, self.candidate, self.policy = logs, candidate, policy
        self.metrics = [m.name for m in policy.metrics]
        needed = [c.id, c.action, c.propensity, *self.metrics]
        if c.cluster in (c.action, c.propensity, *self.metrics):
            raise ContractError("The cluster column cannot also be a metric, value or density")
        if c.cluster and c.cluster not in needed:
            needed.append(c.cluster)
        for path, wanted in ((logs, needed), (candidate, [c.id, c.action])):
            missing = [n for n in wanted if n not in _columns_of(path)]
            if missing:
                raise ContractError(f"{path.name} is missing columns: {', '.join(missing)}")
        text = {c.id, c.cluster}
        self.log_types = {n: pa.string() if n in text else pa.float64() for n in needed}
        self.cand_types = {c.id: pa.string(), c.action: pa.float64()}

    def batches(self, unique: UniqueIds | None = None) -> Iterator[NumberBatch]:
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
            require_text(log, c.id, start, self.logs)
            require_text(cand, c.id, start, self.candidate)
            differ = pc.not_equal(log.column(c.id), cand.column(c.id)).to_numpy(
                zero_copy_only=False
            )
            if differ.any():
                raise ContractError(
                    f"Decision ids differ at row {first_true(differ, start)}: "
                    "both files must list the same decisions in the same order"
                )
            if unique:
                unique.add(log.column(c.id), np.arange(start, start + log.num_rows))
            density = numeric(log, [c.propensity], start, self.logs)[:, 0]
            if (density <= 0).any():
                row = first_true(density <= 0, start)
                raise ContractError(f"Propensity density at row {row} must be positive")
            yield NumberBatch(
                numeric(log, [c.action], start, self.logs)[:, 0],
                density,
                numeric(cand, [c.action], start, self.candidate)[:, 0],
                numeric(log, self.metrics, start, self.logs),
                unit_hashes(log, c.cluster, start, start, self.logs),
            )
            start += log.num_rows
        if start == 0:
            raise ContractError("Decision log is empty")


def evaluate_continuous(
    logs: Path,
    candidate: Path,
    policy: ReleasePolicy,
    previous_candidates: int = 0,
    same_rules: bool = True,
    *,
    bounds: tuple[float, float] | None = None,
) -> dict[str, Any]:
    """Judge a candidate that chooses numbers.

    `bounds` is the range the old system could choose from. Without it, the smallest and largest
    logged values are used. Raises ContractError for files that break the contract.
    """
    require_no_segments(policy)
    reader = _Reader(Path(logs), Path(candidate), policy)
    unique = UniqueIds(policy.columns.id)
    seen = Spread()
    low, high = math.inf, -math.inf
    for batch in reader.batches(unique):
        a = batch.action
        if bounds is not None:
            outside = (a < bounds[0]) | (a > bounds[1])
            if outside.any():
                row = first_true(outside, seen.n)
                raise ContractError(f"Logged value at row {row} is outside the given bounds")
        seen.add(a)
        low, high = min(low, float(a.min())), max(high, float(a.max()))
    unique.check()
    if bounds is not None:
        low, high = bounds
    spread = seen.value()
    if not (high > low and spread > 0):
        raise ContractError("Every logged value is the same, so no other value can be judged")
    return judge_numbers(
        reader.batches(),
        policy,
        bandwidth=bandwidth_for(spread, seen.n),
        low=low,
        high=high,
        clustered=policy.columns.cluster is not None,
        previous_candidates=previous_candidates,
        same_rules=same_rules,
    )
