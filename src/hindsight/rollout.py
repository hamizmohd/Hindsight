"""Should a gradual rollout hold, advance, complete or roll back? Pure logic, no I/O.

Input convention
    ``history[i]`` is the snapshot for stage ``i``: totals *cumulative since the rollout began*, as
    of the latest observation made while stage ``i`` was live. The last entry is current. The
    traffic of stage ``i`` alone is therefore ``history[i] - history[i - 1]``.

Estimator
    Arms are only ever compared within a stage, so a shift in traffic share or in the baseline
    between stages cannot create a Simpson's paradox. Stage differences of means ``d_k`` are
    pooled with weights ``h_k = n_c n_t / (n_c + n_t)`` (Mantel-Haenszel weights)::

        W = sum h_k        estimate = sum h_k d_k / W        V = sum h_k^2 var(d_k)

    The estimand is the ``h``-weighted average of the stage effects (the effect itself if it does
    not change over time).

Confidence sequence
    The asymptotic confidence sequence of Waudby-Smith, Arbour, Sinha, Kennedy and Ramdas
    ("Time-uniform central limit theory and asymptotic confidence sequences", arXiv 2103.06476),
    the normal-mixture boundary used with a plug-in variance (see also arXiv 2302.10108)::

        estimate -+ sqrt(V (1 + r/W) log((1 + W/r) / (2a)^2)) / W

    Each side is a one-sided bound at error ``a``. ``r`` only chooses where the sequence is
    tightest. It is fixed by the plan before any data, so it cannot affect validity.

    Why pooling stays valid when advancing depends on earlier results: ``sum h_k d_k`` is, to
    first order, a martingale. Each new unit is randomised with the share of its stage, which is
    fixed before the unit arrives (predictable), and the weights depend on assignment counts only,
    never on outcomes.

Assumptions
    * Units are independent, and each is counted once, in one stage and one arm.
    * Within a stage a unit reaches the candidate with probability ``share``, independently of its
      outcome, and control traffic is concurrent.
    * Outcomes have more than two finite moments, and are recorded equally fast in both arms.

    This is an *asymptotic* guarantee: the error rate approaches its nominal value as the sample
    at the first look grows. No rollback or completion is allowed until the smaller arm has
    ``MIN_ARM_UNITS`` units. For 0/1 metrics, passing by this bound also needs ``MIN_EVENTS``
    expected events and non-events (at the rate of both arms together). A rollback does not: that
    number stays low when a small candidate arm fails next to a large healthy one, so it would
    hide the harm. The approximation is weakest there, and simulations support it, not a proof.
    From these sizes on it is reasonable for conversion-like and mildly skewed outcomes. Very
    heavy tails (revenue dominated by a few units) need far more, so cap or winsorise such
    metrics before adding them up.

Error budget (``alpha`` is per kind of mistake)
    * False rollback (every metric truly meets its limit): at most ``alpha`` over the whole
      rollout. Each of the ``m`` metrics gets ``alpha / m`` (Bonferroni), one-sided.
    * False completion (some metric truly misses its limit): at most ``alpha``. COMPLETE needs
      every metric to pass at once (an intersection-union test), so no split over metrics.
    A given truth allows only one of the two mistakes, so ``alpha`` is not halved between them.

Late harm
    Pooled with a long good time, harm that begins late shows slowly. So the results since later
    starting points are judged too, each alone and with the same kind of bound. A new start is set
    once the smaller arm has another ``late_units``, which depends on how many units arrived and
    never on what they did. Within the ``alpha / m`` of a metric, the whole keeps four fifths and
    start ``k`` (from 1) may spend ``1 / (k (k + 1))`` of the last fifth. All parts together are
    at most ``alpha / m`` however many starts there are, and the union bound needs no independence
    between them. Only a few old starts are kept, which can only lower the error. This can fail a
    metric but never pass it. See ``benchmarks/rollout_calibration.py`` for what it gains.

Quiet metrics
    A guardrail such as errors may never fire, and then there is no variance to work with. For a
    metric that counts yes/no events, "no more than U" is still provable. If X_i is 0 or 1 with
    conditional mean p_i, then ``exp(-sum X_i + (1 - 1/e) sum p_i)`` is a supermartingale, so by
    Ville's inequality, at every moment at once with probability 1 - a::

        sum p_i <= (sum X_i + log(1/a)) / (1 - 1/e)

    The harm cannot exceed the bound for the arm in which events are bad. The stage weights ``h_k``
    differ from the unit counts, which the ratio of the extreme weights covers. This bound can only
    pass a metric, never fail it, and spends a tenth of its ``alpha``.

Units with several events
    A user who meets 20 decisions can fail 20 times. If that happens to 1 user in 1,000, the first
    few thousand may show none of them, and the variance looks as small as if there were none. So
    the lower bound of a metric with yes/no events also covers a user who has not been seen yet.
    With ``L`` for ``(1 + r / W) log((1 + W / r) / (2 a)^2)`` it is the ``d`` that solves ::

        d^2 = L (V / W^2 + s d),   s = the third over the second moment of what one unit adds

    ``s`` is taken as if ``L`` more users had been seen whose every decision went wrong. This is
    the same idea as in ``skew.py``. Without it, 16% of such models at their limit completed.
    If a metric should rise, that user may also be one whose successes all vanish. How many events
    one user can have is taken from the log, as the number of decisions that the user behind an
    average decision has: a few busy users can do more harm than the average of all would allow.
    The upper bound, which rolls back, stays as it is. If every unit has one decision, so does the
    lower one. See ``benchmarks/rollout_repeats.py``.

Sample ratio mismatch
    Exact and valid at every sample size: a Beta mixture likelihood ratio against the known share
    in each stage (Lindon and Malek, arXiv 2011.03567), multiplied over stages. By Ville's
    inequality it ever exceeds ``1 / max_split_imbalance_p`` with at most that probability.

Fallbacks
    When the new model cannot be reached, the current one answers. Such a request still counts for
    the new model, because moving it would no longer compare random groups. But it says nothing
    about the new model: with a share ``f`` of them, every difference is seen as ``1 - f`` of its
    size, and a model that is down looks exactly as good as the current one. So a rollout cannot
    advance or complete while ``f`` is above ``max_fallback_share``. At the default of 5%, harm is
    understated by at most a twentieth of itself. Harm that shows all the same still rolls back.
    Routers know and report this a little later than the results may come, so ``service`` lets a
    rollout go further only once they have reported again. ``following`` says how.

Decisions are stateless: the caller must treat ROLLBACK and COMPLETE as final.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from enum import StrEnum
from typing import Any

import numpy as np
from numpy.typing import NDArray

from .errors import ContractError
from .quantiles import betaln

Float = NDArray[np.float64]

MIN_ARM_UNITS = 100  # below this the normal approximation is not trusted
MIN_EVENTS = 10.0  # expected in the smaller arm
_SPLIT_CONCENTRATION = 500.0  # how tightly the mismatch alternative sits around the share
_QUIET = 0.1  # part of alpha kept for metrics with too few events for the normal bound
_LATE = 0.2  # part of alpha kept for harm that begins late
_LARGEST = 1e100  # keeps squares of totals finite


MIN_SHARE = 1e-4


@dataclass(frozen=True)
class ArmTotals:
    """Cumulative since the rollout began."""

    count: int  # independent units, e.g. users
    total: tuple[float, ...]  # per metric: sum of per-unit outcomes
    total_squares: tuple[float, ...]


@dataclass(frozen=True)
class StageTotals:
    share: float
    candidate: ArmTotals
    control: ArmTotals


@dataclass(frozen=True)
class Start:
    """A moment to judge from, see "Late harm": the running totals of both arms at that time."""

    number: int  # from 1, counting those that are no longer kept
    stage: int
    candidate: ArmTotals
    control: ArmTotals


@dataclass(frozen=True)
class LiveMetric:
    name: str
    sign: float  # +1 if higher is better, -1 if lower is better
    min_improvement: float  # absolute difference of per-unit means, positive is better
    # Average number of yes/no events one unit could have, if that is what the metric counts.
    # Then a metric that stays quiet can still be proven: see "Quiet metrics" above.
    events_per_unit: float | None = None


@dataclass(frozen=True)
class RolloutPlan:
    stages: tuple[float, ...] = (0.01, 0.05, 0.25, 0.5)
    min_units_per_stage: int = 500  # in each arm
    alpha: float = 0.05
    max_split_imbalance_p: float = 0.0001  # sample ratio mismatch alarm
    holdback: float = 0.0  # share that keeps the old model afterwards, see ``aging``
    max_fallback_share: float = 0.05  # of the new model's requests, see "Fallbacks" above

    def __post_init__(self) -> None:
        stages = self.stages
        if not isinstance(stages, tuple) or not stages or not all(map(_is_number, stages)):
            raise ContractError("Plan stages must be a non-empty tuple of traffic shares")
        if not all(0 < s < 1 for s in stages):
            raise ContractError("Every stage share must be above 0 and below 1")
        if any(b <= a for a, b in itertools.pairwise(stages)):
            raise ContractError("Stage shares must be strictly increasing")
        if stages[0] < MIN_SHARE:
            raise ContractError(f"The first stage needs at least {MIN_SHARE:.2%} of traffic")
        if not _is_count(self.min_units_per_stage) or not 2 <= self.min_units_per_stage <= 10**9:
            raise ContractError("min_units_per_stage must be a whole number from 2 to 10^9")
        if not _is_number(self.alpha) or not 0 < self.alpha <= 0.25:
            raise ContractError("alpha must be above 0 and at most 0.25")
        p = self.max_split_imbalance_p
        if not _is_number(p) or not 0 < p < 1:
            raise ContractError("max_split_imbalance_p must be above 0 and below 1")
        if self.holdback != 0 or isinstance(self.holdback, bool):
            check_holdback(self.holdback)
            if 1 - self.holdback < stages[-1]:
                raise ContractError("The last stage already leaves fewer users than the holdback")
        f = self.max_fallback_share
        if not _is_number(f) or not 0 <= f <= 0.5:
            raise ContractError("max_fallback_share must be from 0 to 0.5")


@dataclass(frozen=True)
class Fallbacks:
    """How many of the new model's requests the current model answered, where routers can tell."""

    requests: int  # to the new model, in this step
    answered: int  # of these, by the current model
    recent: float = 0.0  # the share lately, which a long good time cannot hide

    def problem(self, limit: float) -> str | None:
        """Why nobody may go further now, or None."""
        share = self.answered / self.requests if self.requests else 0.0
        if max(share, self.recent) <= limit:
            return None
        seen, when = (share, "in this step") if share > limit else (self.recent, "lately")
        return (
            f"the new model could not be reached for {seen * 100:.3g}% of its requests {when}, and "
            "the current model answered them. Results cannot show how good the new model is until "
            f"this is at most {limit * 100:.3g}%. Check that it runs and can be reached."
        )


class Action(StrEnum):
    HOLD = "hold"
    ADVANCE = "advance"
    ROLLBACK = "rollback"
    COMPLETE = "complete"


@dataclass(frozen=True)
class MetricStatus:
    """Positive is better. ``low`` and ``high`` are separate one-sided anytime-valid bounds.

    All three numbers are None while there is nothing to compare or no variation yet.
    """

    name: str
    estimate: float | None
    low: float | None
    high: float | None
    outcome: str  # "pass", "fail" or "uncertain"
    # If the harm was found in the newest units alone: how many. All numbers are then about them.
    since: int | None = None


@dataclass(frozen=True)
class Decision:
    action: Action
    reason: str
    stage: int  # index into plan.stages, from 0
    metrics: tuple[MetricStatus, ...]
    split_mismatch: bool = False
    paused: bool = False
    waiting: str | None = None  # since when it holds only until the routers have reported

    def to_dict(self) -> dict[str, Any]:
        return {
            **({"paused": True} if self.paused else {}),
            **({"waiting": self.waiting} if self.waiting else {}),
            "action": self.action.value,
            "reason": self.reason,
            "stage": self.stage,
            "metrics": [
                {k: v for k, v in asdict(m).items() if k != "since" or v is not None}
                for m in self.metrics
            ],
            "split_mismatch": self.split_mismatch,
        }


def check_holdback(holdback: object) -> None:
    if not _is_number(holdback) or not 0.001 <= holdback <= 0.5:  # type: ignore[operator]
        raise ContractError("holdback, the share that keeps the old model, must be 0.001 to 0.5")


def _is_count(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: object) -> bool:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return False
    return abs(value) <= _LARGEST  # False for NaN and infinity too


def _check_sums(count: float, total: float, squares: float, scale: float, where: str) -> None:
    """``scale`` is the size of the cumulative sums, which bounds the rounding error."""
    slack = 1e-9 * scale
    if squares < -slack:
        raise ContractError(f"{where}: total_squares cannot be negative or decrease")
    if count == 0:
        if abs(total) > 1e-9 * math.sqrt(scale) or squares > slack:
            raise ContractError(f"{where}: totals changed although no units were added")
    elif total * total > count * (squares + slack) * (1 + 1e-9):
        raise ContractError(
            f"{where}: impossible sums, total squared exceeds count times total_squares. "
            "total_squares must be the sum of each unit's outcome squared"
        )


def _check_arm(arm: ArmTotals, metrics: int, where: str) -> None:
    if not isinstance(arm, ArmTotals):
        raise ContractError(f"{where}: expected arm totals")
    if not _is_count(arm.count) or not 0 <= arm.count <= 10**15:
        raise ContractError(f"{where}: count must be a whole number from 0 to 10^15")
    for field, values in (("total", arm.total), ("total_squares", arm.total_squares)):
        if not isinstance(values, tuple | list) or len(values) != metrics:
            raise ContractError(f"{where}: {field} needs one value per metric ({metrics})")
        if not all(map(_is_number, values)):
            raise ContractError(f"{where}: {field} must hold finite numbers of at most 1e100")
    for total, squares in zip(arm.total, arm.total_squares, strict=True):
        _check_sums(arm.count, total, squares, abs(squares), where)


def _per_stage(
    history: Sequence[StageTotals], metrics: int, start: Start | None = None
) -> tuple[Float, Float, Float]:
    """Validate snapshots and difference them. With a ``start``, only what came after it.

    Returns counts (arm x stage) and totals and squares (arm x metric x stage); arm 0 is the
    candidate.
    """
    stages = len(history)
    counts = np.zeros((2, stages))
    totals, squares = np.zeros((2, metrics, stages)), np.zeros((2, metrics, stages))
    for a, name in enumerate(("candidate", "control")):
        previous = ArmTotals(0, (0.0,) * metrics, (0.0,) * metrics)
        if start:
            previous = getattr(start, name)
            _check_arm(previous, metrics, f"Start {start.number} {name}")
        for k, stage in enumerate(history):
            arm: ArmTotals = getattr(stage, name)
            where = f"Stage {k} {name}"
            _check_arm(arm, metrics, where)
            added = arm.count - previous.count
            if added < 0:
                raise ContractError(
                    f"{where}: count went down. Each history entry must be cumulative since the "
                    "rollout began, not the traffic of one stage"
                )
            counts[a, k] = added
            for j in range(metrics):
                t = arm.total[j] - previous.total[j]
                q = arm.total_squares[j] - previous.total_squares[j]
                _check_sums(added, t, q, abs(arm.total_squares[j]), where)
                totals[a, j, k], squares[a, j, k] = t, q
            previous = arm
    return counts, totals, squares


def _divide(a: Float, b: Float) -> Float:
    out: Float = np.divide(a, b, out=np.zeros(np.broadcast(a, b).shape), where=b > 0)
    return out


def _spread(count: Float, total: Float, squares: Float) -> Float:
    """Sum of squared deviations from the mean; rounding noise counts as zero."""
    out: Float = squares - _divide(total * total, count)
    return np.where(out > 1e-12 * np.abs(squares), out, 0.0)


def _tuning(plan: RolloutPlan, alpha: float | None = None) -> float:
    """The mixture parameter ``r``: tightest near four times the smallest stage."""
    log = -2 * math.log(2 * (plan.alpha if alpha is None else alpha))
    return 4 * plan.min_units_per_stage / (log + math.log1p(log))


def _sequence(
    counts: Float,
    totals: Float,
    squares: Float,
    r: float,
    alphas: tuple[float, float],
    lumps: tuple[int, float] | None = None,
) -> tuple[Float, Float, Float, NDArray[np.bool_]]:
    """One metric. Inputs are per stage, shape (arm, ..., stage), arm 0 the candidate.

    ``alphas`` are the one-sided errors of the lower and upper bound. Returns estimate, low, high
    (NaN while undefined) and whether there is enough data to act. Vectorised over the middle axes
    so that the calibration benchmark runs exactly this code.

    ``lumps`` are the arm in which events are bad for the candidate, and how many of them one unit
    can have. See "Units with several events" above.
    """
    n_c, n_t = counts
    used = (n_c > 0) & (n_t > 0)  # a stage with one empty arm offers no comparison
    counts, totals, squares = counts * used, totals * used, squares * used
    n_c, n_t = counts
    n = n_c + n_t

    # Variance within stages, both arms together: a stable target that ignores baseline drift.
    both = _spread(n, totals.sum(axis=0), squares.sum(axis=0))
    pooled = _divide(both.sum(axis=-1), (n - used).sum(axis=-1))[..., None]
    # Floored at the pooled value: a small arm that happens to show few events would otherwise
    # look precise exactly when it looks bad.
    var = np.maximum(_divide(_spread(counts, totals, squares), counts - 1), pooled)
    h = _divide(n_c * n_t, n)
    mean = _divide(totals, counts)
    w = h.sum(axis=-1)
    estimate = _divide((h * (mean[0] - mean[1])).sum(axis=-1), w)
    v = (h * h * (_divide(var[0], n_c) + _divide(var[1], n_t))).sum(axis=-1)

    known = (w > 0) & (v > 0)
    safe = np.where(known, w, 1.0)
    squared = [(1 + r / safe) * np.log((1 + safe / r) / (2 * a) ** 2) for a in alphas]
    halves = [np.sqrt(v * k) / safe for k in squared]
    if lumps is not None:
        arm, size = lumps
        seen = _divide(squares.sum(axis=(0, -1)), np.abs(totals.sum(axis=(0, -1))))
        # How far one unit moves the estimate per event, at the stage where that is most.
        reach, other = (_divide(counts[1 - a], n).max(axis=-1) / safe for a in (arm, 1 - arm))
        spread, k = v / safe**2, squared[0]
        # In the other arm, a unit that lacks all the events it would have had does the same.
        one = np.maximum(np.maximum(size, seen) * reach, seen * other)
        slope = _divide(seen * reach * spread + k * one**3, spread + k * one**2)
        half = k * slope / 2
        wider = half + np.sqrt(half**2 + k * spread)
        halves[0] = np.where(np.maximum(size, seen) > 1 + 1e-9, wider, halves[0])
    estimate = np.where(known, estimate, np.nan)

    total, square = totals.sum(axis=(0, -1)), squares.sum(axis=(0, -1))
    units = n.sum(axis=-1)
    smaller = np.minimum(n_c.sum(axis=-1), n_t.sum(axis=-1))
    total = np.abs(total)  # a "lower is better" metric arrives with its sign turned
    zero_one = np.isclose(total, square, rtol=1e-12, atol=0) & (total <= units)
    # Only 0/1 data has countable events; other metrics rely on the unit floor.
    events = np.where(zero_one, np.minimum(total, units - total) * _divide(smaller, units), np.inf)
    ready = known & (smaller >= MIN_ARM_UNITS) & (events >= MIN_EVENTS)
    return estimate, estimate - halves[0], estimate + halves[1], ready


def whole_alpha(alpha: float) -> float:
    """What the test of all results together may spend on finding harm."""
    return (1 - _LATE) * alpha


def late_alpha(alpha: float, number: int) -> float:
    """What the test of the results since this start may spend."""
    return _LATE * alpha / (number * (number + 1))


def late_units(plan: RolloutPlan) -> int:
    """Units of the smaller arm from one start to the next, and before one says anything."""
    return max(plan.min_units_per_stage, MIN_ARM_UNITS)


def still_kept(number: int, newest: int) -> bool:
    """Close together among the newest and thinned out before, so that there are always few."""
    age = newest - number
    return number % (1 << max((age // 2).bit_length() - 1, 0)) == 0


def _late_harm(
    plan: RolloutPlan,
    metric: LiveMetric,
    windows: Sequence[tuple[Start, Float, Float, Float]],
    index: int,
    share: float,
) -> MetricStatus | None:
    """The clearest harm in the results since any later start. ``share`` is this metric's alpha."""
    found: MetricStatus | None = None
    for start, counts, totals, squares in windows:
        alpha = late_alpha(share, start.number)
        estimate, low, high, _ = _sequence(
            counts,
            metric.sign * totals[:, index],
            squares[:, index],
            _tuning(plan, alpha),
            (alpha, alpha),
        )
        if high < metric.min_improvement and (found is None or high < (found.high or 0.0)):
            found = MetricStatus(
                metric.name, float(estimate), float(low), float(high), "fail", int(counts.sum())
            )
    return found


def _quiet_low(
    counts: Float, totals: Float, sign: float, events_per_unit: float, alpha: float
) -> float:
    """The worst effect a metric with hardly any events could still hide. Per stage, raw units."""
    used = (counts > 0).all(axis=0)
    arm = 0 if sign < 0 else 1  # the arm in which more events would be bad for the candidate
    weights = counts[1 - arm, used] / counts[:, used].sum(axis=0)  # h over this arm's units
    units, events = float(counts[arm, used].sum()), float(totals[arm, used].sum())
    most = (events - math.log(alpha)) / (1 - math.exp(-1))
    return -events_per_unit * most / units * float(weights.max() / weights.min())


def _split_log_evidence(counts: Float, shares: Float) -> Float:
    """Log e-value against the planned shares, from counts (arm, ..., stage)."""
    n_c, n_t = counts
    a, b = _SPLIT_CONCENTRATION * shares, _SPLIT_CONCENTRATION * (1 - shares)
    out: Float = (
        betaln(a + n_c, b + n_t) - betaln(a, b) - n_c * np.log(shares) - n_t * np.log1p(-shares)
    ).sum(axis=-1)
    return out


def check_metrics(metrics: Sequence[LiveMetric]) -> None:
    m = len(metrics)
    if m == 0:
        raise ContractError("A rollout needs at least one metric")
    for metric in metrics:
        if metric.sign not in (-1, 1):
            raise ContractError(f"Metric {metric.name!r}: sign must be 1 or -1")
        if not _is_number(metric.min_improvement):
            raise ContractError(f"Metric {metric.name!r}: min_improvement must be a finite number")
    if len({metric.name for metric in metrics}) != m:
        raise ContractError("Metric names must be unique")


def judge_metrics(
    metrics: Sequence[LiveMetric],
    counts: Float,
    totals: Float,
    squares: Float,
    r: float,
    alpha: float,
    harm_alpha: float | None = None,
) -> tuple[MetricStatus, ...]:
    """Compare every metric with its limit. Arrays as from ``_per_stage``.

    ``alpha`` bounds the chance that any metric at its limit ever fails, and the chance that all
    of them ever pass at once although one misses its limit. ``harm_alpha`` replaces it for the
    first of the two.
    """
    out = []
    harm_alpha = alpha if harm_alpha is None else harm_alpha
    enough = counts[:, (counts > 0).all(axis=0)].sum(axis=1).min() >= MIN_ARM_UNITS
    zero_one = (totals >= 0).all(axis=(0, 2)) & np.isclose(
        totals.sum(axis=(0, 2)), squares.sum(axis=(0, 2)), rtol=1e-12, atol=0
    )
    for j, metric in enumerate(metrics):
        estimate, low, high, ready = _sequence(
            counts,
            metric.sign * totals[:, j],
            squares[:, j],
            r,
            (
                alpha * (1 if metric.events_per_unit is None else 1 - _QUIET),
                harm_alpha / len(metrics),
            ),
            None
            if metric.events_per_unit is None
            else (0 if metric.sign < 0 else 1, metric.events_per_unit),
        )
        outcome = "uncertain"
        # Harm needs only the unit floor. Next to a large healthy arm, the expected number of
        # events in a small one stays low however badly the candidate fails.
        if enough and high < metric.min_improvement:
            outcome = "fail"
        elif ready and low > metric.min_improvement:
            outcome = "pass"
        elif not ready and metric.events_per_unit is not None and enough and zero_one[j]:
            quiet = _quiet_low(
                counts, totals[:, j], metric.sign, metric.events_per_unit, _QUIET * alpha
            )
            low = np.asarray(quiet)
            if quiet > metric.min_improvement:
                outcome = "pass"
        point, lower, upper = (None if math.isnan(v) else float(v) for v in (estimate, low, high))
        out.append(MetricStatus(metric.name, point, lower, upper, outcome))
    return tuple(out)


def decide(
    plan: RolloutPlan,
    metrics: Sequence[LiveMetric],
    history: Sequence[StageTotals],
    fallbacks: Fallbacks | None = None,  # None: no router can tell
    starts: Sequence[Start] = (),
    *,
    dual: bool = False,
) -> Decision:
    """Judge the rollout from everything seen so far. Safe to call after every observation."""
    check_metrics(metrics)
    if not history:
        raise ContractError("History is empty; add the current stage's totals")
    if len(history) > len(plan.stages):
        raise ContractError(
            f"History has {len(history)} stages but the plan has only {len(plan.stages)}"
        )
    for k, (seen, planned) in enumerate(zip(history, plan.stages, strict=False)):
        if not _is_number(seen.share) or not math.isclose(seen.share, planned, rel_tol=1e-9):
            raise ContractError(f"Stage {k} share must be {planned:g}, as in the plan")

    counts, totals, squares = _per_stage(history, len(metrics))
    stage = len(history) - 1
    statuses = judge_metrics(
        metrics,
        counts,
        totals,
        squares,
        _tuning(plan),
        plan.alpha,
        whole_alpha(plan.alpha) / (2 if dual else 1),
    )
    windows = []
    for start in starts:
        since = _per_stage(history[start.stage :], len(metrics), start)
        used = (since[0] > 0).all(axis=0)
        if since[0][:, used].sum(axis=1).min() >= late_units(plan):
            windows.append((start, *since))
    statuses = tuple(
        s
        if s.outcome == "fail"
        else _late_harm(plan, m, windows, j, plan.alpha / ((2 if dual else 1) * len(metrics))) or s
        for j, (m, s) in enumerate(zip(metrics, statuses, strict=True))
    )
    failed = [s.name for s in statuses if s.outcome == "fail"]
    unproven = [s.name for s in statuses if s.outcome != "pass"]

    shares = np.array(plan.stages[: stage + 1])
    mismatch = bool(_split_log_evidence(counts, shares) >= -math.log(plan.max_split_imbalance_p))
    candidate, control = (int(c) for c in counts[:, stage])

    def result(action: Action, reason: str) -> Decision:
        return Decision(action, reason, stage, statuses, mismatch)

    if failed:
        reason = (
            f"Roll back: {' and '.join(failed)} got clearly worse than allowed on live traffic."
        )
        if newest := [f"the newest {s.since:,} units for {s.name}" for s in statuses if s.since]:
            reason += f" This shows in {' and '.join(newest)}, not yet in all results together."
        if mismatch:
            reason += " The traffic split is also off, so check the router."
        return result(Action.ROLLBACK, reason)
    if mismatch:
        seen_split = ", ".join(
            f"stage {k}: {int(c)} of {int(c + t)} units on the candidate, expected {s:.3g}"
            for k, (c, t, s) in enumerate(zip(*counts, shares, strict=True))
        )
        return result(
            Action.HOLD,
            f"Hold: sample ratio mismatch ({seen_split}). Units are being lost or assigned "
            "wrongly, so the comparison cannot be trusted. Fix the router or logging, then "
            "start a new rollout.",
        )
    if problem := fallbacks and fallbacks.problem(plan.max_fallback_share):
        return result(Action.HOLD, f"Hold: {problem}")
    needed = plan.min_units_per_stage
    if candidate < needed or control < needed:
        return result(
            Action.HOLD,
            f"Hold: this step needs {needed} units in each group and has {candidate} with the new "
            f"model and {control} with the current one.",
        )
    if stage < len(plan.stages) - 1:
        # Going further is not an all-clear, so the reason names what is still open.
        still = f" Not proven yet: {', '.join(unproven)}." if unproven else ""
        return result(
            Action.ADVANCE,
            f"Advance to {plan.stages[stage + 1] * 100:g}% of traffic: enough units, and no metric "
            f"is confidently worse than its limit.{still}",
        )
    if not unproven:
        return result(
            Action.COMPLETE, "Complete: every metric is confidently better than its limit."
        )
    # What would count if nobody could have more than one result.
    calm = judge_metrics(
        [replace(m, events_per_unit=m.events_per_unit and 1.0) for m in metrics],
        *(counts, totals, squares, _tuning(plan), plan.alpha, whole_alpha(plan.alpha)),
    )
    unmet = "".join(
        f" Not met yet: one user can have about {m.events_per_unit:.3g} results of {m.name}, and "
        "too few users were seen to know that none of them fails every time."
        for m, s, c in zip(metrics, statuses, calm, strict=True)
        if s.outcome != "pass" and c.outcome == "pass"
    )
    return result(
        Action.HOLD,
        f"Hold: not yet proven for {', '.join(unproven)}. Keep collecting data (a verdict also "
        f"needs {MIN_ARM_UNITS} units in each arm, and yes/no metrics about {MIN_EVENTS:.0f} "
        f"events).{unmet}",
    )
