"""Is the log still like the traffic the model will meet?

Two checks, both in bounded memory:

* `TemporalDrift`: does the candidate's improvement change along the log? Rows arrive in log
  order and are cut into equal time blocks.
* `compare_contexts`: have recent contexts (no outcomes needed) moved away from the log?

Users make many decisions and reappear later, so every standard error is a delete-one-bucket
jackknife that removes a user from all blocks, and from both samples, at once.

Significance alone never raises an alarm on size: with millions of rows everything is
"significant". A finding needs an effect that is large enough to matter, with a margin for
sampling noise.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pyarrow as pa
from scipy import stats

from .config import ReleasePolicy
from .data import (
    MAX_SEGMENT_VALUES,
    MISSING,
    Float,
    Hash,
    Int,
    _columns_of,
    _read,
    hash_ints,
    hash_strings,
)
from .errors import ContractError

OTHER, NEW = "(other)", "(new)"
_CELLS = 128  # fine time cells kept; neighbours merge when full, so memory never grows
_TOP_VALUES = 50
_SAMPLE = 40_000  # log rows kept to place bin edges
_RFF = 64
_PSI_FLOOR = 1e-4


@dataclass(frozen=True)
class Thresholds:
    """Where a statistically real change becomes one worth acting on."""

    # Temporal. 1% one-sided, shared by metrics and windows: a false refusal costs a re-collection.
    alpha_time: float = 0.01
    # Share of the headroom (improvement above the requirement) still present in recent data.
    # Below a half the log-wide average overstates what to expect; below a quarter it is mostly
    # history.
    faded_kept: float = 0.5
    gone_kept: float = 0.25
    # Contexts. 0.1 standard deviations is the usual limit for calling two groups balanced
    # (Austin 2009); 0.25 is where reweighting and regression stop being trustworthy
    # (Imbens and Rubin 2015).
    smd_moderate: float = 0.1
    smd_major: float = 0.25
    # Population stability index: the long-standing credit scoring convention.
    psi_moderate: float = 0.1
    psi_major: float = 0.25
    # Recent decisions about values the log has never seen have no evidence at all.
    new_moderate: float = 0.01
    new_major: float = 0.05
    # Distance between mean vectors in log standard deviations, correlations allowed for. It
    # catches many small shifts together, so it is allowed to be twice the single-feature limit.
    distance_moderate: float = 0.25
    distance_major: float = 0.5
    correlation_moderate: float = 0.1
    correlation_major: float = 0.25
    alpha_context: float = 0.05
    min_recent_rows: int = 200


def _se(replicates: Float) -> Float:
    """Jackknife standard error over the first axis."""
    g = len(replicates)
    out: Float = np.sqrt((g - 1) / g * ((replicates - replicates.mean(axis=0)) ** 2).sum(axis=0))
    return out


def _div(a: Float, b: Float) -> Float:
    out: Float = np.divide(a, b, out=np.zeros(np.broadcast(a, b).shape), where=b > 0)
    return out


# --------------------------------------------------------------------------- change over time


@dataclass(frozen=True)
class BlockEstimate:
    first_row: int  # 1-based, inclusive
    last_row: int
    estimate: float
    low: float
    high: float
    effective_sample: float
    mean_weight: float


@dataclass(frozen=True)
class MetricDrift:
    """Improvements are signed so positive is better."""

    metric: str
    outcome: str  # stable | varies | faded | gone | not_judged
    overall: float | None  # this and the other effects are None when not judged
    earlier: float | None
    recent: float | None
    recent_low: float | None
    recent_high: float | None
    recent_share: float  # of the log that "recent" covers
    drop: float | None  # earlier minus recent
    drop_low: float | None
    trend: float | None  # fitted change from the start of the log to its end
    trend_p: float  # one-sided, for a decline
    heterogeneity_p: float
    blocks: tuple[BlockEstimate, ...]
    finding: str


@dataclass(frozen=True)
class TemporalReport:
    status: str  # stable | varies | faded | gone | not_judged: the worst metric
    decisions: int
    metrics: tuple[MetricDrift, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


_SEVERITY = ("not_judged", "stable", "varies", "faded", "gone")


class TemporalDrift:
    """Accumulates per-row doubly robust differences in log order.

    `bucket` must identify the independent unit (all of a user's rows share one bucket).
    """

    def __init__(
        self,
        names: Sequence[str],
        signs: Sequence[float],
        requirements: Sequence[float],
        buckets: int = 200,
        blocks: int = 8,
        thresholds: Thresholds | None = None,
    ) -> None:
        if not len(names) == len(signs) == len(requirements) or not names:
            raise ValueError("names, signs and requirements need one entry per metric")
        if not 4 <= blocks <= 16 or buckets < 2 * blocks:
            raise ValueError("use 4 to 16 blocks and at least twice as many buckets")
        self.names = tuple(names)
        self.signs = np.asarray(signs, float)
        self.requirements = tuple(float(v) for v in requirements)
        self.buckets, self.blocks = buckets, blocks
        self.thresholds = thresholds or Thresholds()
        self._width, self._rows = 1, 0
        self._n = np.zeros((_CELLS, buckets))
        self._sum = np.zeros((_CELLS, buckets, len(names)))
        self._w, self._ww = np.zeros(_CELLS), np.zeros(_CELLS)

    @classmethod
    def for_policy(cls, policy: ReleasePolicy, blocks: int = 8) -> TemporalDrift:
        return cls(
            [m.name for m in policy.metrics],
            [m.sign for m in policy.metrics],
            [m.min_improvement for m in policy.metrics],
            policy.statistics.buckets,
            blocks,
        )

    def _merge(self) -> None:
        for a in (self._n, self._sum, self._w, self._ww):
            merged = a[0::2] + a[1::2]
            a[: _CELLS // 2] = merged
            a[_CELLS // 2 :] = 0
        self._width *= 2

    def add(self, bucket: Int, weight: Float, difference: Float) -> None:
        """One batch: bucket index, weight and (n x metrics) DR difference in raw units."""
        n = len(bucket)
        if len(weight) != n or difference.shape != (n, len(self.names)):
            raise ValueError("bucket, weight and difference must describe the same rows")
        if not n:
            return
        while (self._rows + n - 1) // self._width >= _CELLS:
            self._merge()
        cell = (self._rows + np.arange(n)) // self._width
        key = cell * self.buckets + bucket
        size = _CELLS * self.buckets
        self._n += np.bincount(key, minlength=size).reshape(_CELLS, self.buckets)
        for j in range(len(self.names)):
            self._sum[:, :, j] += np.bincount(key, difference[:, j], size).reshape(
                _CELLS, self.buckets
            )
        self._w += np.bincount(cell, weight, _CELLS)
        self._ww += np.bincount(cell, weight * weight, _CELLS)
        self._rows += n

    def result(self) -> TemporalReport:
        rows, k = self._rows, self.blocks
        used = self._n.sum(axis=0) > 0
        g = int(used.sum())
        if rows < 100 * k or g < 2 * k:
            return self._unjudged(
                f"only {rows:,} decisions from {g} independent groups; change over time needs "
                f"at least {100 * k:,} decisions and {2 * k} groups"
            )
        start = np.arange(_CELLS) * self._width
        middle = start + np.clip(rows - start, 0, self._width) / 2
        block = np.where(start < rows, (middle * k / rows).astype(int), -1)
        if any(not (block == b).any() for b in range(k)):
            return self._unjudged("the log is too short to cut into equal time blocks")
        member = np.stack([block == b for b in range(k)]).astype(float)  # k x cells
        n = member @ self._n[:, used]  # k x g
        total = np.einsum("kc,cgm->kgm", member, self._sum[:, used]) * self.signs
        size = member @ (self._n.sum(axis=1))
        ess = _div((member @ self._w) ** 2, member @ self._ww)
        mean_w = (member @ self._w) / size
        edges = np.r_[0, np.cumsum(size)].astype(int)
        results = tuple(
            self._metric(j, n, total[:, :, j], size, ess, mean_w, edges)
            for j in range(len(self.names))
        )
        status = max((r.outcome for r in results), key=_SEVERITY.index)
        return TemporalReport(status, rows, results)

    def _unjudged(self, why: str) -> TemporalReport:
        metrics = tuple(
            MetricDrift(
                name, "not_judged", None, None, None, None, None, 0.0, None, None, None, 1.0, 1.0,
                (),
                f"{name}: change over time was not checked, because {why}.",
            )
            for name in self.names
        )  # fmt: skip
        return TemporalReport("not_judged", self._rows, metrics)

    def _metric(
        self,
        j: int,
        n: Float,
        s: Float,
        size: Float,
        ess: Float,
        mean_w: Float,
        edges: npt.NDArray[np.int_],
    ) -> MetricDrift:
        th, k, g = self.thresholds, self.blocks, n.shape[1]
        name, need = self.names[j], self.requirements[j]
        theta = s.sum(axis=1) / n.sum(axis=1)
        reps = _div(s.sum(axis=1)[:, None] - s, n.sum(axis=1)[:, None] - n).T  # g x k
        cov = np.cov(reps, rowvar=False, bias=True) * (g - 1)
        se = np.sqrt(np.diag(cov))
        z = float(stats.t.ppf(0.975, g - 1))
        blocks = tuple(
            BlockEstimate(
                int(edges[b]) + 1,
                int(edges[b + 1]),
                float(theta[b]),
                float(theta[b] - z * se[b]),
                float(theta[b] + z * se[b]),
                float(ess[b]),
                float(mean_w[b]),
            )
            for b in range(k)
        )
        overall = float(s.sum() / n.sum())

        # Two window lengths, because a change may be abrupt and new, or older and larger.
        tail = sorted({max(1, k // 8), max(2, k // 4)})
        tests = len(self.names) * (len(tail) + 1)
        critical = float(stats.t.ppf(1 - th.alpha_time / tests, g - 1))

        def pooled(part: slice) -> tuple[float, Float]:
            top, bottom = s[part].sum(axis=0), n[part].sum(axis=0)
            loo = _div(top.sum() - top, bottom.sum() - bottom)
            return float(top.sum() / bottom.sum()), loo

        windows = []
        for length in tail:
            earlier, earlier_loo = pooled(slice(0, k - length))
            recent, recent_loo = pooled(slice(k - length, k))
            drop = earlier - recent
            drop_se = float(_se(earlier_loo - recent_loo))
            score = drop / drop_se if drop_se > 0 else 0.0
            windows.append((score, length, earlier, recent, drop, drop_se, float(_se(recent_loo))))
        score, length, earlier, recent, drop, drop_se, recent_se = max(windows)

        # Straight line through the blocks, against their position in the log.
        position = (edges[:-1] + edges[1:]) / 2 / edges[-1]
        centred = position - np.average(position, weights=size)
        slope_of = size * centred / float(size @ centred**2)
        slope = float(slope_of @ theta)
        slope_se = float(np.sqrt(max(slope_of @ cov @ slope_of, 0.0)))
        trend_score = -slope / slope_se if slope_se > 0 else 0.0
        trend_p = float(stats.t.sf(trend_score, g - 1))

        contrast = np.eye(k - 1, k) - np.eye(k - 1, k, 1)
        gap = contrast @ theta
        wald = float(gap @ np.linalg.pinv(contrast @ cov @ contrast.T) @ gap)
        f = wald * (g - k + 1) / ((k - 1) * (g - 1))
        het_p = float(stats.f.sf(f, k - 1, g - k + 1))

        def kept(before: float, now: float) -> float:
            headroom = before - need
            return (now - need) / headroom if headroom > 0 else 1.0

        severity = "stable"
        candidates = []
        if score > critical:
            candidates.append(kept(earlier, recent))
        if trend_score > critical:
            # The fitted value at the newest end against the average the verdict is based on.
            end = overall + slope * (1 - float(np.average(position, weights=size)))
            candidates.append(kept(overall, end))
        if candidates and min(candidates) <= th.gone_kept:
            severity = "gone"
        elif candidates and min(candidates) <= th.faded_kept:
            severity = "faded"
        elif het_p < th.alpha_time / len(self.names):
            severity = "varies"

        share = float(size[k - length :].sum() / size.sum())
        # One precision for the whole sentence: two digits of the interval's half-width.
        half = z * recent_se
        digits = 4 if not half > 0 else min(9, max(0, 1 - math.floor(math.log10(half))))
        now = (
            f"the newest {share:.0%} of the log shows {recent:+.{digits}f} "
            f"({recent - half:+.{digits}f} to {recent + half:+.{digits}f}) against "
            f"{earlier:+.{digits}f} before (requirement {need:+.4g})"
        )
        finding = {
            "gone": f"{name}: the improvement has gone in recent data: {now}. Do not ship on the "
            "log-wide average; find out what changed, then judge a log collected since.",
            "faded": f"{name}: the improvement is fading: {now}. Expect less than the headline "
            "figure; judge the newest data on its own before a wide rollout.",
            "varies": f"{name}: the improvement is uneven over the log, without a proven decline "
            "that matters. Check for campaigns, outages or releases in the log period.",
            "stable": f"{name}: no decline that matters was found; {now}.",
        }[severity]
        return MetricDrift(
            name,
            severity,
            overall,
            earlier,
            recent,
            recent - z * recent_se,
            recent + z * recent_se,
            share,
            drop,
            drop - critical * drop_se,
            slope,
            trend_p,
            het_p,
            blocks,
            finding,
        )


# --------------------------------------------------------------------------- recent contexts


@dataclass(frozen=True)
class ContextBatch:
    features: Float  # n x features, NaN where missing
    categories: tuple[pa.Array, ...]  # one string array per segment column, nulls allowed
    unit: Hash


@dataclass(frozen=True)
class FeatureShift:
    name: str
    kind: str  # number | category
    level: str  # none | moderate | major
    smd: float | None  # recent minus log, in log standard deviations
    smd_low: float | None  # lower bound on its size
    psi: float  # bias corrected
    psi_low: float
    missing_log: float
    missing_recent: float
    new_share: float  # recent rows with a value the log never had
    new_values: tuple[str, ...]
    finding: str


@dataclass(frozen=True)
class OverallShift:
    distance: float  # between the numeric mean vectors, bias corrected
    distance_low: float
    correlation_change: float  # largest change in any pairwise correlation
    correlation_change_low: float
    correlation_pair: tuple[str, str] | None
    mmd: float  # squared kernel mean discrepancy, random Fourier features
    p_value: float  # of the joint test: are the two distributions the same?


@dataclass(frozen=True)
class ContextDrift:
    level: str  # none | moderate | major | not_judged
    log_rows: int
    recent_rows: int
    features: tuple[FeatureShift, ...]
    overall: OverallShift | None
    findings: tuple[str, ...]
    notes: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


_LEVELS = ("none", "moderate", "major")


def _level(value: float, moderate: float, major: float) -> int:
    return 2 if value > major else 1 if value > moderate else 0


class _Reference:
    """What the log says, fixed before anything is compared: bin edges, scales, category codes."""

    def __init__(
        self, batches: Iterable[ContextBatch], features: Sequence[str], columns: Sequence[str]
    ) -> None:
        d = len(features)
        rng = np.random.default_rng(0)
        sample, priority = np.empty((0, d)), np.empty(0)
        counts: list[dict[str, int]] = [{} for _ in columns]
        self.rows = 0
        for batch in batches:
            self.rows += len(batch.unit)
            sample = np.vstack([sample, batch.features])
            priority = np.r_[priority, rng.random(len(batch.features))]
            if len(priority) > _SAMPLE:
                keep = np.argpartition(priority, _SAMPLE)[:_SAMPLE]
                sample, priority = sample[keep], priority[keep]
            for name, count, array in zip(columns, counts, batch.categories, strict=True):
                for value, c in _value_counts(array):
                    count[value] = count.get(value, 0) + c
                if len(count) > MAX_SEGMENT_VALUES:
                    raise ContractError(
                        f"Segment column '{name}' has over {MAX_SEGMENT_VALUES:,} distinct values."
                        " It looks like an identifier; segment by a coarser column"
                    )
        if not self.rows:
            raise ContractError("Decision log is empty")

        self.centre, self.scale = np.zeros(d), np.ones(d)
        self.edges: list[Float] = []
        for j in range(d):
            x = sample[:, j][np.isfinite(sample[:, j])]
            if not len(x):
                self.edges.append(np.empty(0))
                continue
            self.centre[j] = x.mean()
            self.scale[j] = x.std() if x.std() > 1e-12 else max(abs(x.mean()), 1.0)
            values = np.unique(x)
            # A flag or small count gets one bin per value; deciles would merge them.
            if len(values) > 10:
                values = np.unique(np.quantile(x, np.arange(1, 10) / 10))
            self.edges.append(values)

        self.codes: list[dict[str, int]] = []
        self.labels: list[list[str]] = []
        for count in counts:
            ranked = sorted((v for v in count if v != MISSING), key=lambda v: (-count[v], v))
            top = ranked[:_TOP_VALUES]
            labels = [*top, OTHER, MISSING, NEW]
            codes = {v: i for i, v in enumerate(top)}
            codes.update(dict.fromkeys(ranked[_TOP_VALUES:], len(top)))
            codes[MISSING] = len(top) + 1
            self.codes.append(codes)
            self.labels.append(labels)

        dims = max(d + len(columns), 1)
        self.project_numbers = rng.normal(0, 1 / np.sqrt(dims), (d, _RFF))
        self.project_values = [
            rng.normal(0, 1 / np.sqrt(2 * dims), (len(labels), _RFF)) for labels in self.labels
        ]
        self.phase = rng.uniform(0, 2 * np.pi, _RFF)


def _value_counts(array: pa.Array) -> Iterator[tuple[str, int]]:
    encoded = array.dictionary_encode(null_encoding="encode")
    counts = np.bincount(
        encoded.indices.to_numpy(zero_copy_only=False), minlength=len(encoded.dictionary)
    )
    for value, count in zip(encoded.dictionary.to_pylist(), counts, strict=True):
        if count:
            yield (MISSING if value is None or value == "" else str(value)), int(count)


class _Sample:
    """Per-bucket sums of one side of the comparison."""

    def __init__(self, ref: _Reference, buckets: int) -> None:
        d = len(ref.edges)
        self.ref, self.g = ref, buckets
        self.rows = 0
        self.n = np.zeros(buckets)
        self.finite = np.zeros((buckets, d))
        self.total = np.zeros((buckets, d))  # standardised values, missing counted as zero
        self.outer = np.zeros((buckets, d, d))
        # One slot per edge interval plus one for missing.
        self.number_bins = [np.zeros((buckets, len(e) + 2)) for e in ref.edges]
        self.value_bins = [np.zeros((buckets, len(v))) for v in ref.labels]
        self.kernel = np.zeros((buckets, _RFF))
        self.unseen: list[dict[str, int]] = [{} for _ in ref.labels]

    def add(self, batch: ContextBatch) -> None:
        n, g, ref = len(batch.unit), self.g, self.ref
        if not n:
            return
        self.rows += n
        bucket = (batch.unit % np.uint64(g)).astype(np.int64)
        order = np.argsort(bucket, kind="stable")
        bucket = bucket[order]
        x = batch.features[order]
        finite = np.isfinite(x)
        z = np.where(finite, (np.where(finite, x, 0) - ref.centre) / ref.scale, 0.0)
        starts = np.flatnonzero(np.r_[True, bucket[1:] != bucket[:-1]])
        present = bucket[starts]
        self.n += np.bincount(bucket, minlength=g)
        self.finite[present] += np.add.reduceat(finite.astype(float), starts, axis=0)
        self.total[present] += np.add.reduceat(z, starts, axis=0)
        if z.shape[1]:
            for i, begin, end in zip(present, starts, np.r_[starts[1:], n], strict=True):
                self.outer[i] += z[begin:end].T @ z[begin:end]

        def tally(target: Float, code: Int) -> None:
            width = target.shape[1]
            target += np.bincount(bucket * width + code, minlength=g * width).reshape(g, width)

        for j, edges in enumerate(ref.edges):
            code = np.where(finite[:, j], np.searchsorted(edges, x[:, j]), len(edges) + 1)
            tally(self.number_bins[j], code.astype(np.int64))
        angle = z @ ref.project_numbers + ref.phase
        for j, array in enumerate(batch.categories):
            encoded = array.dictionary_encode(null_encoding="encode")
            index = encoded.indices.to_numpy(zero_copy_only=False)
            seen = np.bincount(index, minlength=len(encoded.dictionary))
            new = len(ref.labels[j]) - 1
            mapped = np.empty(len(encoded.dictionary), np.int64)
            for i, raw in enumerate(encoded.dictionary.to_pylist()):
                value = MISSING if raw is None or raw == "" else str(raw)
                mapped[i] = ref.codes[j].get(value, new)
                unseen = self.unseen[j]
                if mapped[i] == new and seen[i] and (value in unseen or len(unseen) < 1000):
                    unseen[value] = unseen.get(value, 0) + int(seen[i])
            code = mapped[index][order]
            tally(self.value_bins[j], code)
            angle += ref.project_values[j][code]
        self.kernel[present] += np.add.reduceat(
            np.sqrt(2 / _RFF) * np.cos(angle.astype(np.float32)), starts, axis=0
        )


def _loo(values: Float, used: npt.NDArray[np.bool_]) -> tuple[Float, Float]:
    """Total, and the total without each occupied bucket."""
    kept = values[used]
    total: Float = kept.sum(axis=0)
    return total, total - kept


def _shares(bins: Float) -> Float:
    out = np.maximum(_div(bins, bins.sum(axis=-1, keepdims=True)), _PSI_FLOOR)
    result: Float = out / out.sum(axis=-1, keepdims=True)
    return result


def _psi(log: Float, recent: Float) -> Float:
    p, q = _shares(log), _shares(recent)
    out: Float = ((q - p) * np.log(q / p)).sum(axis=-1)
    return out


def _corrected(point: Float, replicates: Float) -> Float:
    """Jackknife bias correction: distances are never negative, so noise alone inflates them."""
    g = len(replicates)
    out: Float = g * point - (g - 1) * replicates.mean(axis=0)
    return out


def compare_streams(
    log: Callable[[], Iterable[ContextBatch]],
    recent: Iterable[ContextBatch],
    features: Sequence[str],
    columns: Sequence[str],
    buckets: int = 200,
    thresholds: Thresholds | None = None,
) -> ContextDrift:
    """Compare two streams. `log` is called twice: once to fix bins, once to count."""
    th = thresholds or Thresholds()
    if not features and not columns:
        raise ContractError(
            "Nothing to compare: list [columns].features or [segments].columns in the policy"
        )
    ref = _Reference(log(), features, columns)
    old, new = _Sample(ref, buckets), _Sample(ref, buckets)
    for batch in log():
        old.add(batch)
    for batch in recent:
        new.add(batch)
    if not new.rows:
        raise ContractError("The recent contexts file has no rows")
    used = (old.n + new.n) > 0
    g = int(used.sum())
    if new.rows < th.min_recent_rows or (new.n > 0).sum() < 30 or (old.n > 0).sum() < 30:
        finding = (
            f"Drift was not judged: {new.rows:,} recent decisions is too few to tell. Supply at "
            f"least {th.min_recent_rows:,} decisions from 30 or more users."
        )
        return ContextDrift("not_judged", old.rows, new.rows, (), None, (finding,), ())

    tests = len(features) + len(columns)
    critical = float(stats.t.ppf(1 - th.alpha_context / tests, g - 1))
    n0, _ = _loo(old.n, used)
    n1, n1_loo = _loo(new.n, used)
    shifts: list[FeatureShift] = []

    def psi_of(a: Float, b: Float) -> tuple[float, float]:
        total_a, loo_a = _loo(a, used)
        total_b, loo_b = _loo(b, used)
        point, reps = _psi(total_a, total_b), _psi(loo_a, loo_b)
        value = max(float(_corrected(point, reps)), 0.0)
        return value, max(value - critical * float(_se(reps)), 0.0)

    for j, name in enumerate(features):
        t0, t0_loo = _loo(old.total[:, j], used)
        t1, t1_loo = _loo(new.total[:, j], used)
        c0, c0_loo = _loo(old.finite[:, j], used)
        c1, c1_loo = _loo(new.finite[:, j], used)
        smd: float | None = None
        low: float | None = None
        if c0 > 0 and c1 > 0:
            smd = float(t1 / c1 - t0 / c0)
            reps = _div(t1_loo, c1_loo) - _div(t0_loo, c0_loo)
            low = max(abs(smd) - critical * float(_se(reps)), 0.0)
        psi, psi_low = psi_of(old.number_bins[j], new.number_bins[j])
        level = max(
            _level(low or 0.0, th.smd_moderate, th.smd_major),
            _level(psi_low, th.psi_moderate, th.psi_major),
        )
        missing0, missing1 = float(1 - c0 / n0), float(1 - c1 / n1)
        detail = f"PSI {psi:.2f}"
        if smd is not None:
            detail = f"mean moved {smd:+.2f} standard deviations, {detail}"
        if abs(missing1 - missing0) > 0.01:
            detail += f", missing {missing0:.1%} to {missing1:.1%}"
        shifts.append(
            FeatureShift(
                name, "number", _LEVELS[level], smd, low, psi, psi_low, missing0, missing1, 0.0, (),
                _sentence(name, level, detail),
            )
        )  # fmt: skip

    for j, name in enumerate(columns):
        total0, _ = _loo(old.value_bins[j], used)
        total1, loo1 = _loo(new.value_bins[j], used)
        psi, psi_low = psi_of(old.value_bins[j], new.value_bins[j])
        share = float(total1[-1] / n1)
        share_low = share - critical * float(_se(_div(loo1[:, -1], n1_loo)))
        level = max(
            _level(psi_low, th.psi_moderate, th.psi_major),
            _level(share_low, th.new_moderate, th.new_major),
        )
        ranked = sorted(new.unseen[j].items(), key=lambda kv: (-kv[1], kv[0]))
        examples = tuple(v for v, _ in ranked[:5])
        p0, p1 = total0 / n0, total1 / n1
        top = int(np.argmax(np.abs(p1 - p0)))
        detail = f"PSI {psi:.2f}, '{ref.labels[j][top]}' went from {p0[top]:.1%} to {p1[top]:.1%}"
        if share > 0:
            detail += f", {share:.1%} have values the log never had ({', '.join(examples)})"
        shifts.append(
            FeatureShift(
                name, "category", _LEVELS[level], None, None, psi, psi_low,
                float(p0[-2]), float(p1[-2]), share, examples, _sentence(name, level, detail),
            )
        )  # fmt: skip

    overall, level, findings = _overall(old, new, used, features, th)
    worst = max([level, *(_LEVELS.index(s.level) for s in shifts)])
    moved = sorted(
        (s for s in shifts if s.level != "none"),
        key=lambda s: (-_LEVELS.index(s.level), -s.psi, s.name),
    )
    findings = [*(s.finding for s in moved), *findings]
    if not findings:
        findings = [
            "Recent traffic looks like the log: no change large enough to matter was found."
            + (
                " Small differences are statistically detectable but not material."
                if overall.p_value < th.alpha_context
                else ""
            )
        ]
    return ContextDrift(
        _LEVELS[worst], old.rows, new.rows, tuple(shifts), overall, tuple(findings), ()
    )


def _sentence(name: str, level: int, detail: str) -> str:
    if level == 2:
        return (
            f"{name} has changed substantially ({detail}). Do not rely on the offline verdict; "
            "judge a log that includes current traffic."
        )
    if level == 1:
        return (
            f"{name} has shifted ({detail}). Find out why, and watch this group of traffic "
            "during rollout."
        )
    return f"{name} has not changed materially ({detail})."


def _overall(
    old: _Sample,
    new: _Sample,
    used: npt.NDArray[np.bool_],
    features: Sequence[str],
    th: Thresholds,
) -> tuple[OverallShift, int, list[str]]:
    g = int(used.sum())
    n0, n0_loo = _loo(old.n, used)
    n1, n1_loo = _loo(new.n, used)
    k0, k0_loo = _loo(old.kernel, used)
    k1, k1_loo = _loo(new.kernel, used)
    delta = k1 / n1 - k0 / n0
    reps = _div(k1_loo, n1_loo[:, None]) - _div(k0_loo, n0_loo[:, None])
    centred = reps - reps.mean(axis=0)
    cov = (g - 1) / g * centred.T @ centred
    # Under no drift delta is noise with this covariance, so |delta|^2 is a weighted chi-square.
    trace, trace2 = float(np.trace(cov)), float((cov * cov).sum())
    mmd = float(delta @ delta)
    p = 1.0
    if trace2 > 0:
        p = float(stats.chi2.sf(mmd * trace / trace2, trace**2 / trace2))

    distance = distance_low = change = change_low = 0.0
    pair: tuple[str, str] | None = None
    d = len(features)
    if d:
        t0, t0_loo = _loo(old.total, used)
        t1, t1_loo = _loo(new.total, used)
        o0, o0_loo = _loo(old.outer, used)
        o1, o1_loo = _loo(new.outer, used)

        def moments(n: Float, t: Float, o: Float) -> tuple[Float, Float]:
            mean = t / n[..., None]
            cov = o / n[..., None, None] - mean[..., :, None] * mean[..., None, :]
            sd = np.sqrt(np.maximum(np.diagonal(cov, axis1=-2, axis2=-1), 0))
            scale = sd[..., :, None] * sd[..., None, :]
            return mean, _div(cov, np.where(scale > 1e-12, scale, 0))

        mean0, corr0 = moments(np.asarray(n0), t0, o0)
        mean1, corr1 = moments(np.asarray(n1), t1, o1)
        mean0_loo, corr0_loo = moments(n0_loo, t0_loo, o0_loo)
        mean1_loo, corr1_loo = moments(n1_loo, t1_loo, o1_loo)
        ridge = corr0.copy()
        np.fill_diagonal(ridge, 1.0)
        inverse = np.linalg.inv(ridge + 0.01 * np.eye(d))
        shift, shift_loo = mean1 - mean0, mean1_loo - mean0_loo
        point = np.asarray(shift @ inverse @ shift)
        squares = np.einsum("gi,ij,gj->g", shift_loo, inverse, shift_loo)
        square = float(_corrected(point, squares))
        critical = float(stats.t.ppf(1 - th.alpha_context, g - 1))
        distance = float(np.sqrt(max(square, 0)))
        distance_low = float(np.sqrt(max(square - critical * float(_se(squares)), 0)))
        if d > 1:
            gap = np.abs(corr1 - corr0)
            np.fill_diagonal(gap, 0)
            se = _se(corr1_loo - corr0_loo)
            pairs = d * (d - 1) / 2
            bound = gap - float(stats.t.ppf(1 - th.alpha_context / (2 * pairs), g - 1)) * se
            a, b = divmod(int(np.argmax(bound)), d)
            change, change_low = float(gap[a, b]), max(float(bound[a, b]), 0.0)
            pair = (features[a], features[b])

    findings = []
    far = _level(distance_low, th.distance_moderate, th.distance_major)
    if far:
        findings.append(
            f"Taken together the numeric features have moved {distance:.2f} standard deviations. "
            + (
                "Do not rely on the offline verdict; judge a log that includes current traffic."
                if far == 2
                else "Watch the rollout closely."
            )
        )
    bent = _level(change_low, th.correlation_moderate, th.correlation_major)
    if bent and pair:
        findings.append(
            f"The relationship between {pair[0]} and {pair[1]} has changed (correlation differs "
            f"by {change:.2f}). Check how these two are computed before trusting the verdict."
        )
    result = OverallShift(distance, distance_low, change, change_low, pair, mmd, p)
    return result, max(far, bent), findings


def _file_batches(
    path: Path, features: Sequence[str], columns: Sequence[str], cluster: str | None
) -> Iterator[ContextBatch]:
    types = {n: pa.float64() for n in features}
    types.update({n: pa.string() for n in columns})
    if cluster:
        types[cluster] = pa.string()
    start = 0
    for batch in _read(path, types):
        rows = batch.num_rows
        for offset in range(0, rows, 16_384):
            part = batch.slice(offset, 16_384)
            n = part.num_rows
            x = np.empty((n, len(features)))
            for j, name in enumerate(features):
                x[:, j] = part.column(name).to_numpy(zero_copy_only=False)
            unit = hash_ints(np.arange(start, start + n))
            if cluster:
                ids = part.column(cluster)
                # Rows without a user id are treated as their own unit.
                if ids.null_count < n:
                    known = ids.is_valid().to_numpy(zero_copy_only=False)
                    unit[known] = hash_strings(ids.drop_null())
            yield ContextBatch(x, tuple(part.column(c) for c in columns), unit)
            start += n


def check_recent(log: Path, recent: Path, policy: ReleasePolicy) -> dict[str, list[str]]:
    """Refuse an unusable file before any work starts. Returns the columns of both files."""
    names, cluster = {}, policy.columns.cluster
    for label, path in (("Decision log", log), ("Recent contexts file", recent)):
        names[label] = list(_columns_of(path))
        needed = [*policy.columns.features, *policy.segments.columns]
        missing = [n for n in needed if n not in names[label]]
        if missing:
            raise ContractError(f"{label} is missing columns: {', '.join(missing)}")
    if cluster and cluster not in names["Decision log"]:
        raise ContractError(f"Decision log is missing columns: {cluster}")
    return names


def compare_contexts(
    log: Path, recent: Path, policy: ReleasePolicy, thresholds: Thresholds | None = None
) -> ContextDrift:
    """Compare a decision log with a file of recent contexts (CSV or Parquet, no outcomes)."""
    names = check_recent(log, recent, policy)
    features, columns = policy.columns.features, policy.segments.columns
    cluster = policy.columns.cluster
    notes = []
    recent_cluster = cluster if cluster in names["Recent contexts file"] else None
    if cluster and not recent_cluster:
        notes.append(
            f"The recent file has no '{cluster}' column, so its rows were treated as independent "
            "and the uncertainty may be understated. Include it for a sounder answer."
        )
    result = compare_streams(
        lambda: _file_batches(log, features, columns, cluster),
        _file_batches(recent, features, columns, recent_cluster),
        features,
        columns,
        policy.statistics.buckets,
        thresholds,
    )
    return ContextDrift(
        result.level,
        result.log_rows,
        result.recent_rows,
        result.features,
        result.overall,
        result.findings,
        tuple(notes),
    )
