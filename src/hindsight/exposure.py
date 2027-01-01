"""Reconcile independent assignments, observed exposures and completed outcomes.

Use per-customer influence values for the extra per-decision check. A different
denominator never converts a failed per-customer test into a pass.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any

import numpy as np

from .errors import ContractError
from .rollout import (
    MIN_ARM_UNITS,
    Action,
    Decision,
    LiveMetric,
    RolloutPlan,
    _sequence,
    _tuning,
    whole_alpha,
)

COUNTS = ("assigned", "decisions", "decision_squares", "reported")
ARMS = ("candidate", "control")
PRODUCTS = "decision_products"


def validate(value: Mapping[str, Any], sums: Mapping[str, Any], name: str) -> dict[str, Any]:
    """Reject impossible moments before increments can cancel one another."""
    if not any(value.get(k) is not None for k in (*COUNTS, PRODUCTS)):
        return {}  # A legacy report can show harm, never certify success.
    extra: dict[str, Any] = {}
    for field in COUNTS:
        v = value.get(field)
        if type(v) is not int or not 0 <= v <= 2**53:
            raise ContractError(f"{name}: {field} needs a nonnegative integer up to 2^53")
        extra[field] = v
    n = value["count"]
    d, q = extra["decisions"], extra["decision_squares"]
    if (
        extra["assigned"] < n
        or d < n
        or extra["reported"] > d
        or (n == 0 and d != 0)
        or q < d
        or q * n < d * d
        or q > (d - n + 1) ** 2 + n - 1
        or (q - d) % 2
    ):
        raise ContractError(f"{name}: impossible assignment or decision counts")
    products = value.get(PRODUCTS)
    if not isinstance(products, (list, tuple)) or len(products) != len(sums["total"]):
        raise ContractError(f"{name}: supply one decision_products value per metric")
    for x, t, s in zip(products, sums["total"], sums["total_squares"], strict=True):
        if type(x) not in (int, float) or abs(x) > 1e100 or not math.isfinite(x):
            raise ContractError(f"{name}: invalid decision_products")
        # Cauchy-Schwarz on centered exposures and outcomes.
        bound = math.sqrt((q * n - d * d) * max(0.0, s * n - t * t))
        if abs(n * x - d * t) > bound + 1e-9 * max(1, abs(n * x), abs(d * t)) or (not n and x):
            raise ContractError(f"{name}: impossible decision_products")
    extra[PRODUCTS] = list(map(float, products))
    return extra


def add(old: Mapping[str, Any], new: Mapping[str, Any]) -> dict[str, Any]:
    """Used for both the live calculation and audit reconstruction."""
    merged: dict[str, Any] = {"count": old["count"] + new["count"]}
    for k in ("total", "total_squares"):
        merged[k] = [a + b for a, b in zip(old[k], new[k], strict=True)]
    if any(k in old or k in new for k in COUNTS):
        for k in COUNTS:
            merged[k] = old.get(k, 0) + new.get(k, 0)
        zero = [0.0] * len(merged["total"])
        merged[PRODUCTS] = [
            a + b for a, b in zip(old.get(PRODUCTS, zero), new.get(PRODUCTS, zero), strict=True)
        ]
        if old.get("unverified") or any(a["count"] and "assigned" not in a for a in (old, new)):
            merged["unverified"] = True
    return merged


def gap(arm: Mapping[str, Any]) -> str | None:
    if arm.get("unverified") or ("assigned" not in arm and arm["count"]):
        return "missing assignment and decision counts"
    if arm.get("assigned", 0) != arm["count"] or arm.get("reported") != arm.get("decisions"):
        return (
            f"{arm['count']} of {arm['assigned']} assignments and "
            f"{arm['reported']} of {arm['decisions']} outcomes reported"
        )
    return None


def _pause(decision: Decision, why: str) -> Decision:
    return replace(
        decision,
        action=Action.HOLD,
        paused=True,
        reason=f"Paused: {why}. Check logging and the observation window, then restart.",
    )


def guard(
    decision: Decision,
    plan: RolloutPlan,
    metrics: Sequence[LiveMetric],
    stages: Sequence[Mapping[str, Any]],
    factor: float | None,
    limits: Sequence[float] | None = None,
) -> Decision:
    """Require complete reporting and corroborate deployment with a ratio of totals."""
    if decision.action == Action.ROLLBACK:
        return decision
    for name in ARMS:
        if why := gap(stages[-1][name]):
            return _pause(decision, f"{name}: {why}")
    if not any(
        stages[-1][a].get("decisions", 0) > stages[-1][a]["count"] for a in ARMS
    ) and factor in (1, None):
        return decision
    # Convert cumulative snapshots to stage increments. Never compare different stages.
    shape = (2, len(stages))
    counts = np.zeros(shape)
    totals = np.zeros((len(metrics), *shape))
    squares = np.zeros_like(totals)
    mismatch = ""
    for i, stage in enumerate(stages):
        for a, name in enumerate(ARMS):
            now = stage[name]
            old = stages[i - 1][name] if i else {}
            n = now["count"] - old.get("count", 0)
            if n == 0:
                continue
            d = now["decisions"] - old.get("decisions", 0)
            q = now["decision_squares"] - old.get("decision_squares", 0)
            avg = d / n
            counts[a, i] = n
            if factor is not None and n >= MIN_ARM_UNITS:
                se = math.sqrt(max(0, q / n - avg**2) / (n - 1))
                if abs(avg - factor) > max(0.25 * factor, 4 * se):
                    mismatch = (
                        f"{name} stage {i + 1} averaged {avg:.4g} "
                        f"decisions_per_unit, planned {factor:g}"
                    )
            for j in range(len(metrics)):
                y, yy, xy = (
                    now[k][j] - (old[k][j] if k in old else 0)
                    for k in ("total", "total_squares", PRODUCTS)
                )
                rate = y / d
                # Influence = (Y_i - rate*D_i) / mean(D); sum is zero.
                residual = max(0, yy - 2 * rate * xy + rate * rate * q)
                totals[j, a, i] = n * rate
                squares[j, a, i] = residual / avg**2 + n * rate * rate
    if mismatch:
        return _pause(decision, mismatch)
    enough = counts[:, (counts > 0).all(axis=0)].sum(axis=1).min() >= MIN_ARM_UNITS
    unresolved = []
    for j, m in enumerate(metrics):
        limit = limits[j] if limits is not None else m.min_improvement / (factor or 1)
        estimate, low, high, ready = _sequence(
            counts,
            m.sign * totals[j],
            squares[j],
            _tuning(plan),
            (plan.alpha, whole_alpha(plan.alpha) / (2 * len(metrics))),
        )
        if enough and high < limit:
            why = (
                f"{m.name} per-decision improvement is {float(estimate):+.5g} "
                f"with upper bound {float(high):.5g} below {limit:g}"
            )
            if factor == 1:
                return _pause(decision, why)
            return replace(decision, action=Action.ROLLBACK, reason="Roll back: " + why + ".")
        if not (enough and ready and low > limit):
            # A truly silent count can use the original quiet bound only
            # if the live exposure cannot dilute that bound.
            if (
                m.events_per_unit is not None
                and not np.any(squares[j])
                and decision.metrics[j].outcome == "pass"
                and limit < 0
                and (previous_low := decision.metrics[j].low) is not None
                and previous_low > limit
            ):
                continue
            unresolved.append(m.name)
    if unresolved and decision.action == Action.COMPLETE:
        return replace(
            decision,
            action=Action.HOLD,
            reason="Hold: per-decision evidence is inconclusive for " + ", ".join(unresolved) + ".",
        )
    return decision
