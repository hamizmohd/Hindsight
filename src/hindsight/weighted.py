"""Importance-weighted estimates from a stream of (weight, outcomes, unit).

Shared by ranked lists and number choices, which have no per-action outcome model. A decision has
one or more weighted *parts* (one per list position; otherwise just one). The verdict uses the
self-normalised estimate, normalised part by part, with the same delete-one-bucket jackknife,
one-sided error rate and sign convention as engine.py.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pyarrow as pa
import pyarrow.compute as pc

from .config import ReleasePolicy
from .data import MAX_ROWS, Float, Hash, hash_ints, hash_strings
from .engine import HIST_EDGES, Diagnostics, Estimates, Interval, MetricEstimate, around
from .errors import ContractError
from .gate import Check, Report, Verdict, _approval, _decisions_needed, _evidence_checks, _outcome
from .majority import Majority
from .quantiles import norm_ppf, t_ppf
from .sensitivity import Sensitivity
from .skew import ORDER, Skew, Weights, busy, clumping, excess, freedom, outcome_skew, powers

Bool = npt.NDArray[np.bool_]
BALANCE_TAIL = 0.00135  # one test at this level is the engine's three standard errors


@dataclass(frozen=True)
class Balance:
    """The worst of the quantities that must average to their known value."""

    passed: bool
    name: str
    gap: float
    z: float
    tests: int


@dataclass(frozen=True)
class Result:
    estimates: Estimates
    balance: Balance


def _loo(x: Float) -> Float:
    out: Float = x.sum(axis=0) - x
    return out


def _se(replicates: Float) -> Float:
    g = len(replicates)
    spread = ((replicates - replicates.mean(axis=0)) ** 2).sum(axis=0)
    out: Float = np.sqrt((g - 1) / g * spread)
    return out


def _ratio(top: Float, bottom: Float) -> Float:
    out: Float = np.divide(top, bottom, out=np.zeros_like(top), where=bottom > 0)
    return out


class Accumulator:
    """Bucket sums only, so memory does not grow with the log."""

    def __init__(self, policy: ReleasePolicy, parts: int = 1, tests: int = 0):
        g, m = policy.statistics.buckets, len(policy.metrics)
        self.policy = policy
        self.count = np.zeros(g)
        self.present = np.zeros((g, parts))
        self.present_square = 0.0  # of the parts that a decision has
        self.weight = np.zeros((g, parts))
        self.weighted = np.zeros((g, parts, m))
        self.reward = np.zeros((g, m))
        self.test_sum = np.zeros((g, tests))
        self.test_square = np.zeros(tests)
        self.weight_sq = np.zeros(parts)
        self.center: Float | None = None  # near the outcomes, so that their powers keep digits
        self.table = np.zeros((ORDER, ORDER, parts, m))  # sums of w^i y^j
        self.largest_weight = np.zeros(parts)
        self.majority = Majority(m)
        self.low, self.high = np.full(m, np.inf), np.full(m, -np.inf)
        self.at_low, self.at_high = np.zeros(m), np.zeros(m)
        self.values = 0
        self.forced = 0.0
        self.rows = 0.0  # what forced mass is a share of
        self.seen = np.zeros(1 << 22, dtype=bool)
        self.histogram = np.zeros(len(HIST_EDGES) + 1, dtype=np.int64)

    def add(
        self,
        weight: Float,
        outcomes: Float,
        unit: Hash,
        *,
        present: Bool | None = None,
        tests: Float | None = None,
        forced: float = 0.0,
        rows: int | None = None,
    ) -> None:
        """weight: n x parts. outcomes: n x parts x metrics. present: which parts exist.

        `tests` (n x tests) are extra quantities whose mean is zero if the logging is right.
        """
        n, k = weight.shape
        here = np.ones((n, k), bool) if present is None else present
        w = np.where(here, weight, 0.0)
        y = np.where(here[:, :, None], outcomes, 0.0)
        g = len(self.count)
        bucket = (unit % np.uint64(g)).astype(np.int64)

        def total(values: npt.NDArray[Any]) -> Float:
            out: Float = np.asarray(np.bincount(bucket, values, g), dtype=np.float64)
            return out

        self.count += total(np.ones(n))
        for p in range(k):
            self.present[:, p] += total(here[:, p])
            self.weight[:, p] += total(w[:, p])
            for j in range(y.shape[2]):
                self.weighted[:, p, j] += total(w[:, p] * y[:, p, j])
        if here.any():
            center: Float = outcomes[here].mean(axis=0) if self.center is None else self.center
            self.center = center
            for part in np.flatnonzero(here.any(axis=0)):
                rows_here = here[:, part]
                self.table[:, :, part] += powers(w[rows_here, part], y[rows_here, part] - center)
        self.present_square += float((here.sum(axis=1) ** 2).sum())
        per_decision = y.sum(axis=1)
        for j in range(y.shape[2]):
            self.reward[:, j] += total(per_decision[:, j])
        if tests is not None:
            for t in range(tests.shape[1]):
                self.test_sum[:, t] += total(tests[:, t])
            self.test_square[: tests.shape[1]] += (tests**2).sum(axis=0)
        self.weight_sq[:k] += (w**2).sum(axis=0)
        self.largest_weight[:k] = np.maximum(self.largest_weight[:k], np.abs(w).max(axis=0))
        self.majority.add(outcomes[here])
        self._events(outcomes[here])
        self.forced += forced
        self.rows += n if rows is None else rows
        self.seen[(unit >> np.uint64(42)).astype(np.int64)] = True
        typical = w.sum(axis=1) / np.maximum(here.sum(axis=1), 1)
        self.histogram += np.bincount(
            np.searchsorted(HIST_EDGES, typical, "right"), minlength=len(self.histogram)
        )

    def _events(self, values: Float) -> None:
        """Count values away from each extreme in one pass, though the extremes are not known."""
        if not len(values):
            return
        low = np.minimum(self.low, values.min(axis=0))
        high = np.maximum(self.high, values.max(axis=0))
        self.at_low = np.where(low < self.low, 0, self.at_low) + (values == low).sum(axis=0)
        self.at_high = np.where(high > self.high, 0, self.at_high) + (values == high).sum(axis=0)
        self.low, self.high = low, high
        self.values += len(values)

    def finish(self) -> Result:
        policy, cfg = self.policy, self.policy.statistics
        used = self.count > 0
        if used.sum() < 2:
            raise ContractError(
                "All decisions fall in one cluster, so uncertainty cannot be measured"
            )
        count, present = self.count[used], self.present[used]
        weight, weighted, reward = self.weight[used], self.weighted[used], self.reward[used]
        n, buckets = float(count.sum()), len(count)
        critical = float(t_ppf(1 - cfg.effective_alpha, buckets - 1))
        n_loo = _loo(count)

        def snips(c: Float, w: Float, wy: Float, size: Float) -> Float:
            share = c / size[..., None]
            means = _ratio(wy, np.broadcast_to(w[..., None], wy.shape))
            out: Float = (share[..., None] * means).sum(axis=-2)
            return out

        logged = reward.sum(axis=0) / n
        logged_loo = _loo(reward) / n_loo[:, None]
        value = snips(present.sum(axis=0), weight.sum(axis=0), weighted.sum(axis=0), np.asarray(n))
        value_loo = snips(_loo(present), _loo(weight), _loo(weighted), n_loo)
        unbiased = weighted.sum(axis=(0, 1)) / n
        unbiased_loo = _loo(weighted).sum(axis=1) / n_loo[:, None]
        gap_se = _se((unbiased_loo - logged_loo) - (value_loo - logged_loo))

        def interval(point: float, replicates: Float) -> Interval:
            se = float(_se(replicates))
            return Interval(point, se, point - critical * se, point + critical * se)

        skew, weights = self._skew(used)
        results = []
        for j, metric in enumerate(policy.metrics):
            s = metric.sign
            plain = interval(
                s * float(value[j] - logged[j]), s * (value_loo[:, j] - logged_loo[:, j])
            )
            slopes = skew.slopes(weights, n, s, j, cfg.effective_alpha)
            values = freedom(count, float(skew.together[j]), float(skew.weights[j]))
            stricter = t_ppf(1 - cfg.effective_alpha, values)
            main = around(plain.estimate, stricter, plain.se, slopes)
            ips = interval(
                s * float(unbiased[j] - logged[j]), s * (unbiased_loo[:, j] - logged_loo[:, j])
            )
            gap = float(value[j] - unbiased[j])
            results.append(
                MetricEstimate(
                    logged_mean=float(logged[j]),
                    candidate_mean=float(value[j]),
                    dr=main,  # the interval the verdict uses; there is no outcome model here
                    snips=plain,
                    ips=ips,
                    disagreement_z=gap / float(gap_se[j]) if gap_se[j] > 1e-15 else 0.0,
                )
            )

        balance = self._balance(used, n_loo, n)
        totals, sizes = weight.sum(axis=0), present.sum(axis=0)
        # Rarely filled positions barely move the total, so they do not decide the overlap.
        big = sizes >= 0.01 * n
        ess = _ratio(totals**2, self.weight_sq)
        fraction = float(np.min(_ratio(ess, sizes)[big])) if big.any() else 0.0
        share = np.where(totals > 0, _ratio(self.largest_weight, totals) * sizes / n, 1.0)
        events = np.minimum(self.values - self.at_low, self.values - self.at_high)
        events = np.minimum(events, self.majority.others())
        primary = next(m for m in policy.metrics if m.role == "primary")
        return Result(
            Estimates(
                metrics=tuple(results),
                confidence=1 - 2 * cfg.effective_alpha,
                segments=(),
                sensitivity=Sensitivity(primary.name, primary.min_improvement, None, False, ()),
                diagnostics=Diagnostics(
                    decisions=int(n),
                    independent_units=self._units(),
                    occupied_buckets=buckets,
                    events=tuple(int(v) for v in events),
                    effective_sample=fraction * n,
                    max_weight_share=float(share[sizes > 0].max()),
                    max_weight=float(self.largest_weight.max()),
                    mean_weight=float(1 + balance.gap),
                    mean_weight_z=balance.z,
                    unsupported_mass=self.forced / max(self.rows, 1.0),
                    unsupported_actions=(),
                    miscalibrated_actions=(),
                    weight_histogram=tuple(int(v) for v in self.histogram),
                    busy_unit=busy(self.count),
                    results_per_decision=self.present_square / max(float(present.sum()), 1.0),
                ),
            ),
            balance,
        )

    def _skew(self, used: Bool) -> tuple[Skew, Weights]:
        """How far luck shrinks the standard errors, see skew.py. The parts of a list add up."""
        count, reward = self.count[used], self.reward[used]
        metrics = reward.shape[1]
        shifted, squares = np.zeros((ORDER, ORDER, metrics)), np.zeros((2, metrics))
        gain, weights = -reward, np.zeros(len(count))
        largest = 1.0
        for p in np.flatnonzero(self.table[0, 0].any(axis=1) & (self.table[1, 0, :, 0] > 0)):
            present, center = self.present[used, p], self.center
            size, total = self.table[0, 0, p], self.table[1, 0, p]
            scale = (size / total)[0]  # makes the weights of this part average 1
            t = self.table[:, :, p] * scale ** np.arange(ORDER)[:, None, None]
            shifted += excess(t)
            weights += scale * self.weight[used, p] - present
            largest = max(largest, float(scale * self.largest_weight[p]))
            # What one row adds is w (y - candidate's mean) - (y - logged mean). Its square:
            new, old = t[1, 1] / size, t[0, 1] / size
            squares[0] += t[2, 2] - 2 * new * t[2, 1] + new**2 * t[2, 0]
            squares[0] -= 2 * (t[1, 2] - (new + old) * t[1, 1] + new * old * t[1, 0])
            squares[1] += t[0, 2] - old**2 * size
            gain += scale * self.weighted[used, p]
            gain -= scale * self.weight[used, p, None] * (new + center)
            gain += present[:, None] * (old + center)
        squares[0] += squares[1]
        mean = reward.sum(axis=0) / count.sum()
        skew = Skew(
            *outcome_skew(self.table[0].sum(axis=1), shifted[2]),
            together=clumping(gain, count, squares[0]),
            outcomes=clumping(reward - count[:, None] * mean, count, squares[1]),
            weights=clumping(np.repeat(weights[:, None], metrics, axis=1), count, shifted[2, 0]),
        )
        plain = self.table[0].sum(axis=1)
        return skew, Weights.of(shifted, plain[1] / plain[0], largest)

    def _units(self) -> int:
        """Linear counting: distinct units, from how much of a sketch they filled."""
        empty = 1 - np.count_nonzero(self.seen) / len(self.seen)
        return round(-len(self.seen) * float(np.log(max(empty, 1e-7))))

    def _balance(self, used: Bool, n_loo: Float, n: float) -> Balance:
        names: list[str] = []
        gaps: list[float] = []
        errors: list[float] = []
        present, weight = self.present[used], self.weight[used]
        for p in np.flatnonzero(present.sum(axis=0) > 0):
            mean = weight[:, p].sum() / present[:, p].sum()
            left = _loo(present[:, p])
            replicates = np.where(left > 0, _ratio(_loo(weight[:, p]), left), mean)
            where = f" at position {p + 1}" if len(present[0]) > 1 else ""
            names.append("average weight" + where)
            gaps.append(float(mean - 1))
            errors.append(float(_se(replicates)))
        sums = self.test_sum[used]
        for t in np.flatnonzero(self.test_square > 0):
            names.append(f"list consistency test {t + 1}")
            gaps.append(float(sums[:, t].sum() / n))
            errors.append(float(_se(_loo(sums[:, t]) / n_loo)))
        limit = float(norm_ppf(1 - BALANCE_TAIL / max(len(names), 1)))
        z = np.asarray(gaps) / np.maximum(errors, 1e-12)
        bad = (np.abs(gaps) > self.policy.evidence.max_balance_gap) & (np.abs(z) > limit)
        worst = int(np.argmax(np.where(bad | ~bad.any(), np.abs(z), -1)))
        return Balance(not bad.any(), names[worst], gaps[worst], float(z[worst]), len(names))


def require_no_segments(policy: ReleasePolicy) -> None:
    # A limit that is silently not checked would read as a limit that was met.
    if policy.statistics.replicate or any(m.bounded_cost for m in policy.metrics):
        raise ContractError("Replication and bounded_cost require single-action decisions")
    if policy.segments.columns:
        raise ContractError(
            "Group limits are not supported for ranked lists or number choices. Remove the "
            "[segments] table and segment_min_improvement, or evaluate each group's log separately"
        )


def judge(
    result: Result,
    policy: ReleasePolicy,
    *,
    kind: str,
    assumption: str,
    clustered: bool,
    previous_candidates: int,
    same_rules: bool,
    extra_checks: tuple[Check, ...] = (),
) -> dict[str, Any]:
    """Apply the gate's rules and return the same dictionary as Report.to_dict()."""
    est, balance = result.estimates, result.balance
    checks: list[Check] = []
    for check in _evidence_checks(est, policy, clustered, previous_candidates, same_rules):
        if check.name == "Propensities match reality":
            continue  # it needs a fixed set of actions; claiming it passed would be false
        if check.name == "Weights balance":
            check = Check(
                check.name,
                balance.passed,
                f"Of {balance.tests} quantities that should match, the furthest is the "
                f"{balance.name}: off by {balance.gap:+.3f} ({balance.z:+.1f} standard errors). "
                "A real gap means wrong probabilities or choices the log never made.",
            )
        if check.name == "Candidate actions were tried":
            check = Check(
                check.name,
                check.passed,
                f"{est.diagnostics.unsupported_mass:.2%} of the candidate's choices were "
                "impossible in the log, as far as the logged probabilities can show.",
            )
        checks.append(check)
    checks += extra_checks

    outcomes = [_outcome(p, m.dr) for p, m in zip(policy.metrics, est.metrics, strict=True)]
    named = {
        o: [p.name for p, x in zip(policy.metrics, outcomes, strict=True) if x == o]
        for o in ("fail", "uncertain")
    }
    failed_checks = [c.name for c in checks if not c.passed]
    needed = None
    if failed_checks:
        verdict = Verdict.INSUFFICIENT
        summary = f"This log cannot judge the candidate. Failed: {', '.join(failed_checks)}."
    elif named["fail"]:
        verdict = Verdict.BLOCK
        summary = f"The candidate would miss its requirement on: {', '.join(named['fail'])}."
    elif named["uncertain"]:
        verdict = Verdict.INSUFFICIENT
        needed = _decisions_needed(policy, est, outcomes)
        summary = f"The evidence is too weak to decide on: {', '.join(named['uncertain'])}."
        summary += (
            f" About {needed:,} decisions would probably settle it."
            if needed
            else " Collecting more data is unlikely to lead to approval."
        )
    else:
        verdict, summary = _approval(checks, est, policy, clustered)
    # In the summary too, so that every existing view and export shows it.
    summary += f" This answer assumes: {assumption}"
    report = Report(verdict, summary, tuple(checks), tuple(outcomes), needed, est, policy).to_dict()
    report.update(sensitivity=None, kind=kind, assumption=assumption)
    return report


# Strict, streaming file access shared by both file formats.


def numeric(batch: pa.RecordBatch, names: list[str], start: int, path: Path) -> Float:
    out = np.empty((batch.num_rows, len(names)))
    for j, name in enumerate(names):
        out[:, j] = batch.column(name).to_numpy(zero_copy_only=False)
    bad = ~np.isfinite(out)
    if bad.any():
        row, col = np.argwhere(bad)[0]
        raise ContractError(
            f"{path.name}: column '{names[col]}' has a missing or non-finite value at row "
            f"{start + row + 1}"
        )
    return out


def require_text(batch: pa.RecordBatch, name: str, start: int, path: Path) -> None:
    column = batch.column(name)
    missing = column.is_null().to_numpy(zero_copy_only=False) | pc.equal(column, "").fill_null(
        True
    ).to_numpy(zero_copy_only=False)
    if missing.any():
        row = start + int(np.argmax(missing)) + 1
        raise ContractError(f"{path.name}: column '{name}' has a missing value at row {row}")


def first_true(wrong: Bool, start: int) -> int:
    return start + int(np.argmax(wrong)) + 1


def unit_hashes(
    batch: pa.RecordBatch, cluster: str | None, first: int, start: int, path: Path
) -> Hash:
    if cluster is None:
        return hash_ints(np.arange(first, first + batch.num_rows))
    require_text(batch, cluster, start, path)
    return hash_strings(batch.column(cluster))


class UniqueIds:
    """Rejects a decision id that appears twice, holding only the ids."""

    def __init__(self, column: str):
        self.column = column
        self.ids: list[pa.Array] = []
        self.rows: list[npt.NDArray[np.int64]] = []
        self.count = 0

    def add(self, ids: pa.Array, rows: npt.NDArray[np.int64]) -> None:
        self.count += len(ids)
        if self.count > MAX_ROWS:
            raise ContractError(f"Decision log has more than {MAX_ROWS:,} decisions")
        # Catching repeats within a batch stops a tiny compressed file from filling memory.
        if pc.count_distinct(ids).as_py() != len(ids):
            self._fail(ids, rows)
        self.ids.append(ids)
        self.rows.append(rows)

    def check(self) -> None:
        ids = pa.concat_arrays(self.ids)
        if pc.count_distinct(ids).as_py() != len(ids):
            self._fail(ids, np.concatenate(self.rows))

    def _fail(self, ids: pa.Array, rows: npt.NDArray[np.int64]) -> None:
        codes = ids.dictionary_encode().indices.to_numpy()
        _, first = np.unique(codes, return_index=True)
        repeated = np.ones(len(codes), bool)
        repeated[first] = False
        row = int(rows[int(np.argmax(repeated))]) + 1
        raise ContractError(f"Column '{self.column}' repeats a decision id at row {row}")
