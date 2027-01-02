"""Off-policy evaluation on streams.

Two passes over the data, never holding more than one batch:
  1. accumulate ridge-regression sufficient statistics per fold and action;
  2. score every decision with models that never saw its fold, and reduce to bucket sums.

A bucket holds whole clusters, so bucket sums are independent even when one user makes many
decisions. Standard errors come from a delete-one-bucket jackknife over those sums.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .amounts import FewAmounts, Preferred
from .config import Evidence, ReleasePolicy
from .data import Batch, Float, Int, Source
from .drift import TemporalDrift, TemporalReport
from .errors import ContractError, InsufficientUnits
from .majority import Majority
from .opinions import Opinions, OpinionSums
from .quantiles import t_ppf
from .segments import MAX_VALUES, OTHER, Group, SegmentStats
from .sensitivity import OutcomeHistogram, Sensitivity, analyse
from .skew import (
    ORDER,
    AmountStress,
    BinaryExposure,
    Skew,
    Weights,
    busy,
    clumping,
    cluster_scale,
    excess,
    freedom,
    margin,
    outcome_skew,
    powers,
    tail_padding,
)

HIST_EDGES = np.array([0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100])
CELLS = 1 << 14  # groups of whole units, fine enough to show how skewed the weights are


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
    busy_unit: float  # decisions of the unit behind an average decision, see skew.py
    results_per_decision: float = 1.0  # positions of the list behind an average position


@dataclass(frozen=True)
class BucketSums:
    """Sufficient statistics for paired comparisons between candidates on one log."""

    count: Float  # buckets
    doubly_robust: Float  # buckets x metrics, raw units
    cell_weight: Float  # sums of the weights over CELLS groups of units
    skew: Skew
    largest: float  # weight


@dataclass(frozen=True)
class Estimates:
    metrics: tuple[MetricEstimate, ...]
    diagnostics: Diagnostics
    confidence: float  # two-sided level matching the one-sided decision error
    segments: tuple[Group, ...]
    sensitivity: Sensitivity  # of the primary metric
    temporal: TemporalReport | None = None
    opinions: Opinions | None = None  # on the primary metric
    warnings: tuple[FewAmounts, ...] | None = None  # None if it was not checked
    sums: BucketSums | None = None  # internal; never part of a report
    sparse_amounts: tuple[int, ...] = ()
    nominal: tuple[Interval, ...] = ()  # before tail and concentration sensitivity
    binary_allowance: tuple[float, ...] = ()
    assignment_size: float = 1.0
    exposed_propensity: float = 1.0
    local_gap: str = ""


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


class _LocalSupport:
    """Check each action separately where the other actions hide its propensity.

    Use marginal partitions, never their product. A row contributes once per
    partition, so overlapping gaps must not be summed across columns.
    """

    def __init__(self, source: Source, policy: ReleasePolicy):
        self.actions = source.actions
        self.policy = policy
        self.levels: dict[int, set[float]] | None = None
        self.features: list[tuple[int, Float]] = []
        self.segments: list[tuple[int, dict[str, int]]] = []
        self.labels: list[list[str]] = []
        self.sums: list[Float] = []

    def discover(self, batch: Batch) -> None:
        if self.levels is None:
            self.levels = {j: set() for j in range(batch.features.shape[1])}
        for j in list(self.levels):
            values = batch.features[:, j]
            # Inspect a small prefix first to skip continuous features cheaply.
            if len(np.unique(values[: MAX_VALUES + 1])) > MAX_VALUES:
                del self.levels[j]
                continue
            levels = np.unique(values)
            if len(levels) <= MAX_VALUES:
                self.levels[j].update(levels.tolist())
            if len(levels) > MAX_VALUES or len(self.levels[j]) > MAX_VALUES:
                del self.levels[j]

    def seal(self, groups: SegmentStats) -> None:
        names = self.policy.columns.features
        for j, levels in (self.levels or {}).items():
            if len(levels) >= 2:
                name = names[j] if j < len(names) else f"feature {j + 1}"
                self.features.append((j, np.array(sorted(levels))))
                self.labels.append([f"{name}={v:g}" for v in sorted(levels)])
        for j, name in enumerate(groups.columns):
            labels = [value for column, value in groups.groups if column == name]
            self.segments.append((j, {label: i for i, label in enumerate(labels)}))
            self.labels.append([f"{name}={v}" for v in labels])
        self.sums = [np.zeros((4, len(labels), len(self.actions))) for labels in self.labels]

    def add(self, batch: Batch, w: Float) -> None:
        def accumulate(index: int, group: Int) -> None:
            mass, overlap, total, square = self.sums[index]
            _add(mass, group, batch.candidate)
            cell = group * len(self.actions) + batch.action
            for result, values in ((overlap, np.minimum(w, 1)), (total, w), (square, w * w)):
                result += np.bincount(cell, values, result.size).reshape(result.shape)

        for i, (j, levels) in enumerate(self.features):
            codes = np.searchsorted(levels, batch.features[:, j])
            if np.any(codes >= len(levels)) or np.any(levels[codes] != batch.features[:, j]):
                raise ContractError("The decision log changed while it was being read")
            accumulate(i, codes.astype(np.int64))
        if batch.segments is not None:
            for j, mapping in self.segments:
                codes = batch.segments[:, j]
                lookup = np.array(
                    [mapping.get(v, mapping.get(OTHER, -1)) for v in batch.segment_values[j]],
                    dtype=np.int64,
                )
                accumulate(len(self.features) + j, lookup[codes])

    def gap(self, n: float, assignment: float) -> str:
        evidence = self.policy.evidence
        for labels, sums in zip(self.labels, self.sums, strict=True):
            mass, overlap, total, square = sums
            effective = np.divide(total**2, square, out=np.zeros_like(total), where=square > 0)
            # E[min(w,1) 1{A=a}] = min(candidate_a, logger_a). Avoid
            # interpreting ordinary count fluctuations as increased reliance.
            # Use a fixed 5% reference for this diagnostic. A tighter alpha
            # or larger candidate budget must never relax a support requirement.
            noise = np.sqrt(2 * mass * np.log(20.0))
            gained = (overlap == 0) | (mass - overlap > noise)
            sparse = gained & (effective / assignment < evidence.min_events)
            exposed = np.where(sparse, mass, 0.0)
            if exposed.sum() > evidence.max_unsupported_mass * n:
                g, a = np.unravel_index(exposed.argmax(), exposed.shape)
                return (
                    f"Thin action support covers {exposed.sum() / n:.2%} of candidate traffic. "
                    f"In {labels[g]}, action '{self.actions[a]}' has "
                    f"{effective[g, a] / assignment:.1f} effective observations for "
                    f"{mass[g, a]:,.1f} expected candidate choices. Collect fresh randomized "
                    "evidence for this action in the affected contexts."
                )
        return ""


def _cell(batch: Batch) -> Int:
    out: Int = ((batch.unit >> np.uint64(20)) % np.uint64(CELLS)).astype(np.int64)
    return out


def around(point: float, critical: float, se: float, slopes: tuple[float, float]) -> Interval:
    """An interval that allows for luck in its own standard error, see skew.py."""
    below, above = (margin(critical, se, slope) for slope in slopes)
    return Interval(point, se, point - below, point + above)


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
    local = _LocalSupport(source, policy) if k > 2 else None
    temporal = TemporalDrift.for_policy(policy, policy.drift.blocks) if policy.drift else None
    primary = next(j for j, x in enumerate(policy.metrics) if x.role == "primary")
    majority = Majority(m)
    stress = AmountStress(m)
    low, high = np.full(m, np.inf), np.full(m, -np.inf)
    yes_no = np.ones(m, dtype=bool)
    rows_read, total_outcome = 0, np.zeros(m)
    contracts = [(j, x.bounded_cost) for j, x in enumerate(policy.metrics) if x.bounded_cost]
    if contracts and source.clustered:
        raise ContractError("bounded_cost needs independent decisions")
    for _, contract in contracts:
        if contract.min_propensity > 1 / k:
            raise ContractError("Impossible min_propensity for this number of actions")
    for batch in source.batches():
        for j, contract in contracts:
            if np.any(batch.propensity < contract.min_propensity):
                raise ContractError("Observed propensity below bounded_cost.min_propensity")
            cost = batch.outcomes[:, j]
            if np.any((cost < 0) | (cost > contract.maximum)):
                raise ContractError(
                    f"{policy.metrics[j].name} must lie between 0 and bounded_cost.maximum"
                )
        if model is None:
            d = batch.features.shape[1] + 1
            if cfg.folds * k * d * d > 40_000_000:
                raise ContractError("Too many features for this many actions; use fewer features")
            model = _RewardModel(cfg.folds, k, batch.features.shape[1], m, cfg.prior_strength)
        model.update(batch, _bucket(batch, g) % cfg.folds)
        groups.discover(batch)
        if local:
            local.discover(batch)
        majority.add(batch.outcomes)
        stress.add(batch.outcomes)
        low = np.minimum(low, batch.outcomes.min(axis=0))
        high = np.maximum(high, batch.outcomes.max(axis=0))
        yes_no &= ((batch.outcomes == 0) | (batch.outcomes == 1)).all(axis=0)
        rows_read += len(batch.outcomes)
        total_outcome += batch.outcomes.sum(axis=0)
    if model is None:
        raise InsufficientUnits("Decision log is empty")
    model.fit()
    center = total_outcome / rows_read  # powers of large numbers would lose their digits
    groups.seal(g, m)
    if local:
        local.seal(groups)
    outcomes = OutcomeHistogram(float(low[primary]), float(high[primary]))
    others = OpinionSums(g)
    preferred = Preferred(k, yes_no, majority.value)
    exposure = BinaryExposure()

    count, weight, weight_sq = np.zeros(g), np.zeros(g), 0.0
    reward, ips_sum, dr_sum = np.zeros((g, m)), np.zeros((g, m)), np.zeros((g, m))
    inverse = np.zeros((g, k))  # sum of 1/propensity where action a was taken
    taken, mass, max_weight = np.zeros(k), np.zeros(k), 0.0
    min_weight = 1.0
    forced, above, below = 0.0, np.zeros(m), np.zeros(m)
    usual_count = np.zeros(m, dtype=np.int64)
    seen = np.zeros(1 << 22, dtype=bool)  # linear counting sketch of distinct units
    histogram = np.zeros(len(HIST_EDGES) + 1, dtype=np.int64)
    table, gain_sq = np.zeros((ORDER, ORDER, m)), np.zeros(m)
    cell_weight = np.zeros(CELLS)

    for batch in source.batches():
        rows = np.arange(len(batch.action))
        chosen = batch.candidate[rows, batch.action]
        exposure.add(batch.propensity, chosen)
        w = chosen / batch.propensity
        bucket = _bucket(batch, g)
        q = model.predict(batch, bucket % cfg.folds)
        # Certain decisions had no alternative, so any other choice there is unknowable.
        certain = batch.propensity >= 1 - 1e-9
        forced += float((1 - batch.candidate[rows, batch.action])[certain].sum())
        above += (batch.outcomes != low).sum(axis=0)
        below += (batch.outcomes != high).sum(axis=0)
        usual_count += (batch.outcomes == majority.value).sum(axis=0)
        seen[(batch.unit >> np.uint64(42)).astype(np.int64)] = True
        direct = np.einsum("nk,nkm->nm", batch.candidate, q)
        taken_q = q[rows, batch.action]
        dr = direct + w[:, None] * (batch.outcomes - taken_q)
        _add(count, bucket, np.ones(len(w)))
        _add(weight, bucket, w)
        _add(reward, bucket, batch.outcomes)
        _add(ips_sum, bucket, w[:, None] * batch.outcomes)
        _add(dr_sum, bucket, dr)
        gain, centered = dr - batch.outcomes, batch.outcomes - center
        groups.add(batch, bucket, w, gain, centered, (low, high, majority.value))
        if local:
            local.add(batch, w)
        table += powers(w, centered)
        gain_sq += (gain**2).sum(axis=0)
        cell_weight += np.bincount(_cell(batch), w, CELLS)
        if temporal:
            temporal.add(bucket, w, gain)
        outcomes.add(w, batch.outcomes[:, primary])
        others.add(bucket, w, batch.outcomes[:, primary], direct[:, primary], taken_q[:, primary])
        cell = bucket * k + batch.action
        inverse += np.bincount(cell, 1 / batch.propensity, g * k).reshape(g, k)
        preferred.add(batch.action, w, batch.outcomes)
        taken += np.bincount(batch.action, minlength=k)
        mass += batch.candidate.sum(axis=0)
        weight_sq += float(w @ w)
        max_weight = max(max_weight, float(w.max()))
        min_weight = min(min_weight, float(w.min()))
        histogram += np.bincount(np.searchsorted(HIST_EDGES, w, "right"), minlength=len(histogram))

    used, busy_unit = count > 0, busy(count)
    # Include empty buckets in the collision correction used by busy().
    scale = cluster_scale(count, cfg.effective_alpha) if source.clustered else 1.0
    if used.sum() < 2:
        raise InsufficientUnits(
            "All decisions fall in one cluster, so uncertainty cannot be measured"
        )
    count, weight = count[used], weight[used]
    reward, ips_sum, dr_sum, inverse = reward[used], ips_sum[used], dr_sum[used], inverse[used]
    n, buckets = float(count.sum()), len(count)
    critical = float(t_ppf(1 - cfg.effective_alpha, buckets - 1))
    n_loo, w_loo = _leave_one_out(count), _leave_one_out(weight)

    def interval(point: float, replicates: Float) -> Interval:
        se = _jackknife(replicates)
        return Interval(point, se, point - critical * se, point + critical * se)

    shifted = excess(table)
    weights = Weights.of(shifted, table[0, 1] / n, max_weight)
    skew = Skew(
        *outcome_skew(table[0], shifted[2]),
        together=clumping(dr_sum - reward, count, gain_sq),
        outcomes=clumping(reward - count[:, None] * center, count, table[0, 2]),
        weights=clumping(np.repeat(weight[:, None], m, axis=1), count, table[2, 0]),
    )
    results = []
    nominal = []
    # Preserve binary classification under rescaling and sign reversal.
    # A row strictly between the extrema contributes to both counts.
    amounts = {j for j in range(m) if above[j] + below[j] > n or (low[j] != 0 and high[j] != 0)}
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
        se, slopes = _jackknife(dr_reps), skew.slopes(weights, n, sign, j, cfg.effective_alpha)
        # A few very large customers leave less to measure the error with.
        values = freedom(count, float(skew.together[j]), float(skew.weights[j]))
        stricter = t_ppf(1 - cfg.effective_alpha, values)
        nominal.append(around(sign * dr_point, stricter, se, slopes))
        effect = around(sign * dr_point, stricter * scale, se, slopes)
        if j in amounts and usual_count[j] > n / 2:
            size = stress.size(j, rows_read, high[j] - low[j], cfg.effective_alpha)
            gained = tail_padding(size, max_weight - 1, n, cfg.effective_alpha)
            lost = tail_padding(size, 1 - min_weight, n, cfg.effective_alpha)
            base = majority.value[j]
            # A missed amount on an action losing traffic has the opposite
            # effect. For mixed signs use the larger exposure on each side.
            left, right = (low[j] < base, high[j] > base)
            if sign < 0:
                left, right = right, left
            effect = Interval(
                effect.estimate,
                se,
                effect.low - max(gained if left else 0.0, lost if right else 0.0),
                effect.high + max(gained if right else 0.0, lost if left else 0.0),
            )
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

    # Repeated choices by a customer can be one draw. Measure how strongly
    # their importance weights move together, capped at full dependence.
    assignment = min(busy_unit, float(skew.weights[0])) if source.clustered else 1.0
    allowance = exposure.allowance(cfg.effective_alpha, assignment) / n
    mean_w = weight.sum() / n
    w_se = _jackknife(w_loo / n_loo)
    unsupported = np.flatnonzero((taken == 0) & (mass > 0))
    main = policy.metrics[primary]
    return Estimates(
        metrics=tuple(results),
        confidence=1 - 2 * cfg.effective_alpha,
        temporal=temporal.result() if temporal else None,
        opinions=others.result(
            main.name,
            main.sign,
            main.min_improvement,
            cfg.effective_alpha,
            (results[primary].dr.low, results[primary].dr.high),
        ),
        warnings=preferred.result(source.actions, [x.name for x in policy.metrics]),
        sparse_amounts=tuple(
            j for j in preferred.sparse(policy.evidence.min_events) if j in amounts
        ),
        nominal=tuple(nominal),
        binary_allowance=tuple(
            0.0 if j in amounts else float(high[j] - low[j]) * allowance for j in range(m)
        ),
        assignment_size=assignment,
        exposed_propensity=exposure.propensity,
        local_gap=local.gap(n, assignment) if local else "",
        sums=BucketSums(count, dr_sum, cell_weight, skew, max_weight),
        segments=groups.results(skew, clustered=source.clustered),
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
            busy_unit=busy_unit,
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
