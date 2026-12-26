"""Off-policy evaluation on streams.

Two passes over the data, never holding more than one batch:
  1. accumulate ridge-regression sufficient statistics per fold and action;
  2. score every decision with models that never saw its fold, and reduce to bucket sums.

A bucket holds whole clusters, so bucket sums are independent even when one user makes many
decisions. Standard errors come from a delete-one-bucket jackknife over those sums.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from .config import Evidence, ReleasePolicy
from .data import Batch, Float, Int, Source
from .drift import TemporalDrift, TemporalReport
from .errors import ContractError
from .majority import Majority
from .opinions import Opinions, OpinionSums
from .quantiles import harm_margin, t_ppf
from .segments import Group, SegmentStats
from .sensitivity import OutcomeHistogram, Sensitivity, analyse

HIST_EDGES = np.array([0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100])


@dataclass(frozen=True)
class Interval:
    """An effect where positive always means better, whatever the metric's direction."""

    estimate: float
    se: float
    low: float
    high: float


@dataclass(frozen=True)
class MetricEstimate:
    logged_mean: float  # raw units
    candidate_mean: float  # raw units, doubly robust
    dr: Interval
    snips: Interval
    ips: Interval
    disagreement_z: float  # DR against SNIPS


@dataclass(frozen=True)
class Diagnostics:
    decisions: int
    independent_units: int
    occupied_buckets: int
    events: tuple[int, ...]  # per metric, rows that differ from its usual value
    effective_sample: float
    max_weight_share: float
    max_weight: float
    mean_weight: float
    mean_weight_z: float
    unsupported_mass: float
    unsupported_actions: tuple[str, ...]
    miscalibrated_actions: tuple[tuple[str, float], ...]  # action, observed/expected frequency
    weight_histogram: tuple[int, ...]


@dataclass(frozen=True)
class BucketSums:
    """Sufficient statistics for paired comparisons between candidates on one log."""

    count: Float  # buckets
    doubly_robust: Float  # buckets x metrics, raw units


@dataclass(frozen=True)
class Estimates:
    metrics: tuple[MetricEstimate, ...]
    diagnostics: Diagnostics
    confidence: float  # two-sided level matching the one-sided decision error
    segments: tuple[Group, ...]
    sensitivity: Sensitivity  # of the primary metric
    temporal: TemporalReport | None = None
    opinions: Opinions | None = None  # on the primary metric
    sums: BucketSums | None = None  # internal; never part of a report


class _RewardModel:
    """Per-action ridge regression, shrunk towards a model pooled across actions.

    Rarely logged actions borrow strength from the pool. A poor fit costs precision, not validity:
    the doubly robust correction removes its bias as long as the propensities are right.
    """

    def __init__(self, folds: int, actions: int, features: int, metrics: int, strength: float):
        d = features + 1
        self.gram = np.zeros((folds, actions, d, d))
        self.cross = np.zeros((folds, actions, d, metrics))
        self.strength = strength
        self.shift = np.zeros(features)
        self.scale = np.ones(features)
        self.coef: Float = np.empty(0)
        self._scaled = False

    def design(self, batch: Batch) -> Float:
        if not self._scaled:  # a fixed rescaling, for conditioning only
            self.shift = batch.features.mean(axis=0)
            spread = batch.features.std(axis=0)
            self.scale = np.where(spread > 1e-12, spread, np.maximum(np.abs(self.shift), 1.0))
            self._scaled = True
        z = (batch.features - self.shift) / self.scale
        return np.hstack([np.ones((len(z), 1)), z])

    def update(self, batch: Batch, fold_of: Int) -> None:
        actions = self.gram.shape[1]
        x = self.design(batch)
        cell = fold_of * actions + batch.action
        order = np.argsort(cell, kind="stable")
        cell, x, y = cell[order], x[order], batch.outcomes[order]
        starts = np.flatnonzero(np.r_[True, cell[1:] != cell[:-1]])
        for begin, end in zip(starts, np.r_[starts[1:], len(cell)], strict=True):
            fold, action = divmod(int(cell[begin]), actions)
            xs = x[begin:end]
            self.gram[fold, action] += xs.T @ xs
            self.cross[fold, action] += xs.T @ y[begin:end]

    def fit(self) -> None:
        """Fit one model per held-out fold by subtracting that fold's statistics."""
        folds, actions, d, m = self.cross.shape
        eye = np.eye(d)
        self.coef = np.empty((folds, actions, d, m))
        for fold in range(folds):
            gram = self.gram.sum(axis=0) - self.gram[fold]
            cross = self.cross.sum(axis=0) - self.cross[fold]
            # The intercept is barely penalised so the pool keeps the overall mean.
            penalty = np.diag(np.r_[1e-6, np.full(d - 1, self.strength)])
            pooled = np.linalg.solve(gram.sum(axis=0) + penalty, cross.sum(axis=0))
            self.coef[fold] = np.linalg.solve(
                gram + self.strength * eye, cross + self.strength * pooled
            )

    def predict(self, batch: Batch, fold_of: Int) -> Float:
        """Predicted outcome for every action: n x actions x metrics."""
        _, actions, d, m = self.coef.shape
        x = self.design(batch)
        out = np.empty((len(x), actions, m))
        for f in np.unique(fold_of):
            rows = fold_of == f
            flat = self.coef[f].transpose(1, 0, 2).reshape(d, -1)
            out[rows] = (x[rows] @ flat).reshape(-1, actions, m)
        return out


def _bucket(batch: Batch, buckets: int) -> Int:
    out: Int = (batch.unit % np.uint64(buckets)).astype(np.int64)
    return out


def _add(target: Float, bucket: np.ndarray, values: Float) -> None:
    """target[bucket] += values, for one- or two-dimensional values."""
    size = len(target)
    if values.ndim == 1:
        target += np.bincount(bucket, values, size)
    else:
        for j in range(values.shape[1]):
            target[:, j] += np.bincount(bucket, values[:, j], size)


def _jackknife(replicates: Float) -> float:
    g = len(replicates)
    return float(np.sqrt((g - 1) / g * np.sum((replicates - replicates.mean()) ** 2)))


def _leave_one_out(x: Float) -> Float:
    out: Float = x.sum(axis=0) - x
    return out


def estimate(source: Source, policy: ReleasePolicy) -> Estimates:
    cfg = policy.statistics
    k, m, g = len(source.actions), len(policy.metrics), cfg.buckets

    model: _RewardModel | None = None
    groups = SegmentStats(policy)
    temporal = TemporalDrift.for_policy(policy, policy.drift.blocks) if policy.drift else None
    primary = next(j for j, x in enumerate(policy.metrics) if x.role == "primary")
    majority = Majority(m)
    low, high = np.full(m, np.inf), np.full(m, -np.inf)
    for batch in source.batches():
        if model is None:
            d = batch.features.shape[1] + 1
            if cfg.folds * k * d * d > 40_000_000:
                raise ContractError("Too many features for this many actions; use fewer features")
            model = _RewardModel(cfg.folds, k, batch.features.shape[1], m, cfg.prior_strength)
        model.update(batch, _bucket(batch, g) % cfg.folds)
        groups.discover(batch)
        majority.add(batch.outcomes)
        low = np.minimum(low, batch.outcomes.min(axis=0))
        high = np.maximum(high, batch.outcomes.max(axis=0))
    if model is None:
        raise ContractError("Decision log is empty")
    model.fit()
    groups.seal(g, m)
    outcomes = OutcomeHistogram(float(low[primary]), float(high[primary]))
    others = OpinionSums(g)

    count, weight, weight_sq = np.zeros(g), np.zeros(g), 0.0
    reward, ips_sum, dr_sum = np.zeros((g, m)), np.zeros((g, m)), np.zeros((g, m))
    inverse = np.zeros((g, k))  # sum of 1/propensity where action a was taken
    taken, mass, max_weight = np.zeros(k), np.zeros(k), 0.0
    forced, above, below = 0.0, np.zeros(m), np.zeros(m)
    seen = np.zeros(1 << 22, dtype=bool)  # linear counting sketch of distinct units
    histogram = np.zeros(len(HIST_EDGES) + 1, dtype=np.int64)

    for batch in source.batches():
        rows = np.arange(len(batch.action))
        w = batch.candidate[rows, batch.action] / batch.propensity
        bucket = _bucket(batch, g)
        q = model.predict(batch, bucket % cfg.folds)
        # Certain decisions had no alternative, so any other choice there is unknowable.
        certain = batch.propensity >= 1 - 1e-9
        forced += float((1 - batch.candidate[rows, batch.action])[certain].sum())
        above += (batch.outcomes != low).sum(axis=0)
        below += (batch.outcomes != high).sum(axis=0)
        seen[(batch.unit >> np.uint64(42)).astype(np.int64)] = True
        direct = np.einsum("nk,nkm->nm", batch.candidate, q)
        taken_q = q[rows, batch.action]
        dr = direct + w[:, None] * (batch.outcomes - taken_q)
        _add(count, bucket, np.ones(len(w)))
        _add(weight, bucket, w)
        _add(reward, bucket, batch.outcomes)
        _add(ips_sum, bucket, w[:, None] * batch.outcomes)
        _add(dr_sum, bucket, dr)
        groups.add(batch, bucket, w, dr - batch.outcomes, (low, high, majority.value))
        if temporal:
            temporal.add(bucket, w, dr - batch.outcomes)
        outcomes.add(w, batch.outcomes[:, primary])
        others.add(bucket, w, batch.outcomes[:, primary], direct[:, primary], taken_q[:, primary])
        cell = bucket * k + batch.action
        inverse += np.bincount(cell, 1 / batch.propensity, g * k).reshape(g, k)
        taken += np.bincount(batch.action, minlength=k)
        mass += batch.candidate.sum(axis=0)
        weight_sq += float(w @ w)
        max_weight = max(max_weight, float(w.max()))
        histogram += np.bincount(np.searchsorted(HIST_EDGES, w, "right"), minlength=len(histogram))

    used = count > 0
    if used.sum() < 2:
        raise ContractError("All decisions fall in one cluster, so uncertainty cannot be measured")
    count, weight = count[used], weight[used]
    reward, ips_sum, dr_sum, inverse = reward[used], ips_sum[used], dr_sum[used], inverse[used]
    n, buckets = float(count.sum()), len(count)
    critical = float(t_ppf(1 - cfg.effective_alpha, buckets - 1))
    n_loo, w_loo = _leave_one_out(count), _leave_one_out(weight)

    def interval(point: float, replicates: Float) -> Interval:
        se = _jackknife(replicates)
        return Interval(point, se, point - critical * se, point + critical * se)

    two_values = (above + below == n) & (high > low)
    results = []
    for j, metric in enumerate(policy.metrics):
        sign = metric.sign
        r, ips, dr = reward[:, j], ips_sum[:, j], dr_sum[:, j]
        r_loo = _leave_one_out(r)
        logged = r.sum() / n
        total_w = weight.sum()
        snips_point = ips.sum() / total_w - logged if total_w > 0 else 0.0
        with np.errstate(divide="ignore", invalid="ignore"):
            snips_reps = np.nan_to_num(_leave_one_out(ips) / w_loo) - r_loo / n_loo
        dr_point = dr.sum() / n - logged
        dr_reps = (_leave_one_out(dr) - r_loo) / n_loo
        ips_reps = (_leave_one_out(ips) - r_loo) / n_loo
        gap_se = _jackknife(dr_reps - snips_reps)
        gap = dr_point - snips_point
        effect = interval(sign * dr_point, sign * dr_reps)
        if two_values[j]:
            bad = low[j] if sign > 0 else high[j]
            rate = 1 - abs(dr.sum() / n - bad) / (high[j] - low[j])
            size = float(high[j] - low[j])
            margin = harm_margin(critical, effect.se / size, float(rate), weight_sq / n**2)
            effect = replace(effect, low=effect.estimate - margin * size)
        results.append(
            MetricEstimate(
                logged_mean=float(logged),
                candidate_mean=float(dr.sum() / n),
                dr=effect,
                snips=interval(sign * snips_point, sign * snips_reps),
                ips=interval(sign * (ips.sum() / n - logged), sign * ips_reps),
                disagreement_z=float(gap / gap_se) if gap_se > 1e-15 else 0.0,
            )
        )

    mean_w = weight.sum() / n
    w_se = _jackknife(w_loo / n_loo)
    unsupported = np.flatnonzero((taken == 0) & (mass > 0))
    main = policy.metrics[primary]
    return Estimates(
        metrics=tuple(results),
        confidence=1 - 2 * cfg.effective_alpha,
        temporal=temporal.result() if temporal else None,
        opinions=others.result(main.name, main.sign, main.min_improvement, cfg.effective_alpha),
        sums=BucketSums(count, dr_sum),
        segments=groups.results(low, high, two_values),
        sensitivity=analyse(
            outcomes,
            results[primary].logged_mean,
            main.sign,
            main.name,
            main.min_improvement,
        ),
        diagnostics=Diagnostics(
            decisions=int(n),
            independent_units=round(-len(seen) * np.log(max(1 - seen.mean(), 1e-7))),
            occupied_buckets=buckets,
            events=tuple(int(v) for v in np.minimum(np.minimum(above, below), majority.others())),
            effective_sample=float(weight.sum() ** 2 / weight_sq) if weight_sq > 0 else 0.0,
            max_weight_share=max_weight / float(weight.sum()) if weight.sum() > 0 else 1.0,
            max_weight=max_weight,
            mean_weight=float(mean_w),
            mean_weight_z=float((mean_w - 1) / max(w_se, 1e-12)),
            unsupported_mass=float((mass[unsupported].sum() + forced) / n),
            unsupported_actions=tuple(source.actions[i] for i in unsupported[:10]),
            miscalibrated_actions=_calibration(
                source.actions, inverse, n_loo, taken, n, policy.evidence
            ),
            weight_histogram=tuple(int(v) for v in histogram),
        ),
    )


def _calibration(
    actions: tuple[str, ...],
    inverse: Float,
    n_loo: Float,
    taken: Float,
    n: float,
    evidence: Evidence,
) -> tuple[tuple[str, float], ...]:
    """Actions whose logged propensities contradict how often they were really taken.

    If propensities are right, the mean of 1{A=a}/propensity is 1 for every action. Very rare
    actions are skipped because the normal approximation is poor there.

    An action that some contexts rule out has a mean below 1 even with right propensities. With
    `restricted_actions` only a mean above 1 is an error. Propensities overstated for actions the
    candidate uses still show up as weights that do not average 1.
    """
    ratio = inverse.sum(axis=0) / n
    reps = _leave_one_out(inverse) / n_loo[:, None]
    g = len(reps)
    se = np.sqrt((g - 1) / g * ((reps - reps.mean(axis=0)) ** 2).sum(axis=0))
    testable = taken >= 50
    limit = t_ppf(1 - 0.0005 / max(int(testable.sum()), 1), g - 1)
    off = ratio - 1 if evidence.restricted_actions else np.abs(ratio - 1)
    bad = np.flatnonzero(testable & (off > evidence.max_calibration_error) & (off > limit * se))
    worst = bad[np.argsort(-off[bad])][:10]
    return tuple((actions[i], float(ratio[i])) for i in worst)
