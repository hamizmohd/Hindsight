"""Is a model that reached everyone still better than the one it replaced? Pure logic, no I/O.

A finished rollout leaves nobody on the old model, and then nobody can tell a model that has aged
from a quiet season. So a small share of users, the holdback, may stay on the old model. The
comparison stays randomised and concurrent, and what happens to both arms cancels out.

Periods
    One long average would hide a decline that begins after a good year. Traffic is therefore cut
    into periods, each judged on its own units alone. A period is full once its smaller arm has
    ``period_units``. That depends on how many units arrived and never on what they did.

Error budget
    Period ``k`` (from 0) may spend ``alpha / ((k + 1)(k + 2))``, which adds up to ``alpha`` over
    any number of periods. So a model that keeps meeting its limits is called aged with probability
    at most ``alpha`` in its whole life, however often one looks. The union bound needs no
    independence between periods, which matters: the same users come back. Within a period the test
    is the confidence sequence of a rollout, with the same assumptions (see ``rollout``).

    The price is that later periods need stronger evidence: in the twentieth period the interval is
    about 1.6 times as wide as in the first.

Split check
    The rollout multiplies its evidence over stages. Here returning users make periods dependent,
    so each period has its own test and its own part of ``max_split_imbalance_p``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from typing import Any

import numpy as np

from . import exposure
from .errors import ContractError
from .rollout import (
    MIN_ARM_UNITS,
    ArmTotals,
    LiveMetric,
    MetricStatus,
    RolloutPlan,
    StageTotals,
    _per_stage,
    _split_log_evidence,
    check_holdback,
    check_metrics,
    judge_metrics,
)

ARMS = ("candidate", "control")
WEAKER = "The period before was good, but the newest results look weaker. Not clear yet."
PERIOD_STAGES = 4  # a period holds as many units as this many smallest stages of the rollout


@dataclass(frozen=True)
class Period:
    """The units of one period only, unlike the stages of a rollout, which run on."""

    candidate: ArmTotals
    control: ArmTotals


@dataclass(frozen=True)
class PeriodStatus:
    word: str  # "good", "aged", "unclear" or "mismatch"
    full: bool
    metrics: tuple[MetricStatus, ...]
    per_decision: tuple[MetricStatus, ...] = ()
    warning: str = ""


@dataclass(frozen=True)
class Health:
    word: str
    reason: str
    periods: tuple[PeriodStatus, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "word": self.word,
            "reason": self.reason,
            "periods": [asdict(p) for p in self.periods],
        }


def period_units(plan: RolloutPlan) -> int:
    """Units that the smaller arm needs before the next period begins."""
    return PERIOD_STAGES * plan.min_units_per_stage


def is_full(plan: RolloutPlan, candidate: int, control: int) -> bool:
    return min(candidate, control) >= period_units(plan)


def spend(total: float, period: int) -> float:
    """The part of an error budget that belongs to this period, counted from 0."""
    return total / ((period + 1) * (period + 2))


def _tuning(plan: RolloutPlan, holdback: float, alpha: float) -> float:
    """Tightest when a period is full. Known before its first unit arrives."""
    log = -2 * math.log(2 * alpha)
    # Two arms of n and n (1 - h) / h units carry n (1 - h) units' worth of comparison.
    return period_units(plan) * (1 - holdback) / (log + math.log1p(log))


def judge_period(
    plan: RolloutPlan,
    metrics: Sequence[LiveMetric],
    period: Period,
    index: int,
    holdback: float,
    *,
    dual: bool = False,
) -> PeriodStatus:
    history = [StageTotals(1 - holdback, period.candidate, period.control)]
    counts, totals, squares = _per_stage(history, len(metrics))
    alpha = spend(plan.alpha, index)
    statuses = judge_metrics(
        metrics,
        counts,
        totals,
        squares,
        _tuning(plan, holdback, alpha),
        alpha,
        alpha / 2 if dual else alpha,
    )
    evidence = _split_log_evidence(counts, np.array([1 - holdback]))
    if evidence >= -math.log(spend(plan.max_split_imbalance_p, index)):
        word = "mismatch"
    elif any(s.outcome == "fail" for s in statuses):
        word = "aged"
    elif all(s.outcome == "pass" for s in statuses):
        word = "good"
    else:
        word = "unclear"
    return PeriodStatus(word, is_full(plan, period.candidate.count, period.control.count), statuses)


def _reason(word: str, status: PeriodStatus) -> str:
    if word == "aged":
        names = [s.name for s in status.metrics if s.outcome == "fail"]
        names.extend(f"{s.name} per decision" for s in status.per_decision if s.outcome == "fail")
        verb = "is" if len(names) == 1 else "are"
        return (
            f"The new model has aged: {' and '.join(names)} {verb} now clearly worse than allowed."
        )
    if word == "good":
        return "Still better than its limits, against the users who kept the old model."
    if status.warning:
        return status.warning
    if word == "mismatch":
        return (
            "The split between the two models is wrong, so they cannot be compared. "
            "Check the router and the logging."
        )
    return "The newest results neither confirm that the model still meets its limits nor deny it."


def _looks_weak(metrics: Sequence[LiveMetric], period: Period, status: PeriodStatus) -> bool:
    """Not proof of anything, but reason enough not to call the model good on older results."""
    if min(period.candidate.count, period.control.count) < MIN_ARM_UNITS:
        return False
    return any(
        s.estimate is not None and s.estimate < m.min_improvement
        for m, s in zip(metrics, status.metrics, strict=True)
    )


def add(
    periods: list[dict[str, Any]], increment: Mapping[str, Mapping[str, Any]], units: int
) -> list[dict[str, Any]]:
    """Totals as they are saved, with new ones in the open period, or in the next if it is full."""
    zero = [0.0] * len(increment["candidate"]["total"])
    empty = {"count": 0, "total": zero, "total_squares": zero}
    done = list(periods)
    if not done or min(done[-1][name]["count"] for name in ARMS) >= units:
        done.append(dict.fromkeys(ARMS, empty))
    done[-1] = {name: exposure.add(done[-1][name], increment[name]) for name in ARMS}
    return done


def _observed_period(
    plan: RolloutPlan,
    metrics: Sequence[LiveMetric],
    period: Period,
    index: int,
    holdback: float,
    observed: Mapping[str, Any],
    factor: float | None,
    limits: Sequence[float],
) -> PeriodStatus:
    """Do not let higher use per customer hide a lower success rate."""
    original = judge_period(plan, metrics, period, index, holdback)
    if original.word == "mismatch":
        return original
    for name in ARMS:
        if why := exposure.gap(observed[name]):
            if original.word == "aged":
                return original
            return replace(
                original, word="mismatch", warning=f"{name}: {why}. Check outcome reporting."
            )
    repeated = any(observed[a].get("decisions", 0) > observed[a]["count"] for a in ARMS)
    user = judge_period(plan, metrics, period, index, holdback, dual=True)
    warning = "Per-user harm signal. Investigate before continuing."
    if not repeated and factor in (None, 1):
        if original.word == "aged" and user.word != "aged":
            return replace(user, word="mismatch", warning=warning)
        return user
    counts, totals, squares, mismatch = exposure.rates([observed], factor, len(metrics))
    alpha = spend(plan.alpha, index)
    checks = tuple(
        exposure.ratio_status(
            m,
            limits[j],
            counts,
            totals[j],
            squares[j],
            _tuning(plan, holdback, alpha),
            alpha,
            alpha / (2 * len(metrics)),
        )
        for j, m in enumerate(metrics)
    )
    user = replace(user, per_decision=checks)
    if user.word == "aged" or (
        counts.min() >= MIN_ARM_UNITS and any(c.outcome == "fail" for c in checks)
    ):
        return replace(user, word="aged")
    if original.word == "aged":
        return replace(user, word="mismatch", warning=warning)
    if mismatch:
        return replace(user, word="mismatch", warning=f"{mismatch}. Check the observation window.")
    if any(c.outcome != "pass" for c in checks):
        return replace(
            user, word="unclear", warning="The latest per-decision results are inconclusive."
        )
    return user


def watch(
    plan: RolloutPlan,
    metrics: Sequence[LiveMetric],
    periods: Sequence[Period],
    holdback: float,
    *,
    observed: Sequence[Mapping[str, Any]] | None = None,
    factor: float | None = None,
    limits: Sequence[float] | None = None,
) -> Health:
    """Judge a finished rollout from all its periods, oldest first. The last one may be open.

    The newest period that says something counts, but only the open one or the one before it.
    What is older does not describe the model of today. An earlier good period does not count
    while the newest results look weaker than a limit.
    """
    check_metrics(metrics)
    check_holdback(holdback)
    if not periods:
        raise ContractError("There is no period to judge yet")
    if observed is None:
        seen = tuple(judge_period(plan, metrics, p, k, holdback) for k, p in enumerate(periods))
    else:
        if limits is None or len(limits) != len(metrics) or len(observed) != len(periods):
            raise ContractError("Holdback periods need matching exposure totals and policy limits")
        seen = tuple(
            _observed_period(plan, metrics, p, k, holdback, observed[k], factor, limits)
            for k, p in enumerate(periods)
        )
    said = next((p for p in reversed(seen[-2:]) if p.word != "unclear"), seen[-1])
    if said.word == "good" and seen[-1].warning:
        return Health("unclear", seen[-1].warning, seen)
    if said.word == "good" and _looks_weak(metrics, periods[-1], seen[-1]):
        return Health("unclear", WEAKER, seen)
    reason = _reason(said.word, said)
    harmed = [
        m.name for p in seen[-2:] for m in (*p.metrics, *p.per_decision) if m.outcome == "fail"
    ]
    if said.word == "mismatch" and harmed:
        # Not proof while the split is wrong, but nobody may read this as a router problem only.
        names = " and ".join(dict.fromkeys(harmed))
        reason += (
            f" What was measured is clearly worse than allowed: {names}."
            " Treat the new model as harmful until the split is right."
        )
    return Health(said.word, reason, seen)
