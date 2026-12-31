"""What changed between two release policies, in words, and whether it makes approval easier.

Every setting is compared, also ones this file has no words for: a change that goes unmentioned
would be worse than one that is described badly.
"""

from __future__ import annotations

from collections.abc import Set
from typing import Any, Literal, NamedTuple

from .config import Metric, ReleasePolicy, rules_id

Effect = Literal["stricter", "looser", "other"]


class Change(NamedTuple):
    what: str
    old: str
    new: str
    effect: Effect


# Words for a setting, and whether a higher value makes approval harder (1), easier (-1) or neither.
_WORDS: dict[str, tuple[str, int]] = {
    "columns.id": ("Column with the decision id", 0),
    "columns.action": ("Column with the action taken", 0),
    "columns.propensity": ("Column with the probability of the action", 0),
    "columns.cluster": ("Column that links decisions about one person", 0),
    "columns.features": ("Numbers known before the decision", 0),
    "statistics.replicate": ("Require agreement in both halves", 1),
    "statistics.alpha": ("Risk of approving a bad model", -1),
    "statistics.candidate_budget": ("Models one log may judge", 0),
    "statistics.buckets": ("Buckets for the statistics", 0),
    "statistics.folds": ("Folds for the outcome model", 0),
    "statistics.prior_strength": ("Strength of the prior", 0),
    "evidence.min_decisions": ("Fewest decisions", 1),
    "evidence.min_clusters": ("Fewest separate people or units", 1),
    "evidence.min_effective_sample": ("Fewest decisions that count", 1),
    "evidence.max_weight_share": ("Largest share of one decision", -1),
    "evidence.max_unsupported_mass": ("Largest share the log cannot speak for", -1),
    "evidence.max_balance_gap": ("Largest gap in the balance check", -1),
    "evidence.min_events": ("Fewest events per metric", 1),
    "evidence.max_calibration_error": ("Largest error in logged probabilities", -1),
    "evidence.restricted_actions": ("Some actions are not always possible", -1),
    "segments.columns": ("Groups that are checked", 0),
    "segments.stratified": ("Require the declared sampling strata", 1),
    "segments.required": ("Group results required for approval", 0),
    "segments.min_decisions": ("Smallest group that is judged", -1),
    "segments.pairs": ("Combinations of two groups are checked", 1),
    "drift": ("Check that the gain has not faded", 0),
    "drift.blocks": ("Time blocks for that check", 0),
    "choice": ("What one decision is", 0),
}
_METRIC: dict[str, tuple[str, int]] = {
    "bounded_cost": ("cost and logging guarantees", 0),
    "role": ("role", 0),
    "direction": ("better direction", 0),
    "min_improvement": ("smallest acceptable improvement", 1),
    "segment_min_improvement": ("smallest acceptable improvement in any group", 1),
}


def _say(value: Any) -> str:
    if value is None or value == []:
        return "none"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return f"{value:.12g}"
    if isinstance(value, list):
        return ", ".join(map(_say, value))
    if isinstance(value, dict):
        return ", ".join(f"{k} = {_say(v)}" for k, v in value.items() if v is not None)
    return str(value)


def _effect(old: Any, new: Any, harder: int) -> Effect:
    if not harder:
        return "other"
    # Without a limit nothing is required, so any limit is stricter than none.
    low, high = (float("-inf") if v is None else float(v) for v in (old, new))
    return "stricter" if (high > low) == (harder > 0) else "looser"


def _sets(old: Set[object], new: Set[object]) -> Effect:
    if old < new:
        return "stricter"
    return "looser" if new < old else "other"


def _required(policy: ReleasePolicy) -> set[tuple[str, str, str]]:
    return {(r.column, r.value, m) for r in policy.segments.required for m in r.metrics}


def _requirement(m: Metric) -> str:
    groups = m.segment_min_improvement
    return f"{m.role}, {m.direction}, at least {_say(m.min_improvement)}" + (
        "" if groups is None else f", in any group at least {_say(groups)}"
    )


def _metrics(old: ReleasePolicy, new: ReleasePolicy) -> list[Change]:
    before, after = ({m.name: m for m in p.metrics} for p in (old, new))
    found = []
    for name in dict.fromkeys((*before, *after)):
        a, b = before.get(name), after.get(name)
        if a is None and b is not None:
            found.append(Change(f"{name}: requirement", "none", _requirement(b), "stricter"))
        elif b is None and a is not None:
            found.append(Change(f"{name}: requirement", _requirement(a), "none", "looser"))
        elif a is not None and b is not None:
            theirs = b.model_dump(mode="json")
            for key, value in a.model_dump(mode="json").items():
                if value != theirs[key]:
                    label, harder = _METRIC.get(key, (key, 0))
                    effect = _effect(value, theirs[key], harder)
                    if key == "bounded_cost" and None in (value, theirs[key]):
                        effect = "stricter" if value is None else "looser"
                    found.append(Change(f"{name}: {label}", _say(value), _say(theirs[key]), effect))
    return found


def changes(old: ReleasePolicy, new: ReleasePolicy) -> list[Change]:
    """Empty exactly when both policies ask for the same. Their display names do not count."""
    if rules_id(old) == rules_id(new):
        return []
    found = _metrics(old, new)
    before, after = (p.model_dump(mode="json", exclude={"name", "metrics"}) for p in (old, new))
    for part, was in before.items():
        now = after[part]
        if was == now:
            continue
        if not (isinstance(was, dict) and isinstance(now, dict)):  # a part switched on or off
            label = _WORDS.get(part, (part, 0))[0]
            effect: Effect = "other"
            if part == "drift":
                effect = "stricter" if was is None else "looser"
            found.append(Change(label, _say(was), _say(now), effect))
            continue
        for key, value in was.items():
            if value == now[key]:
                continue
            path = f"{part}.{key}"
            label, harder = _WORDS.get(path, (path, 0))
            effect = _effect(value, now[key], harder)
            if path == "segments.columns":
                effect = _sets(set(value), set(now[key]))
            elif path == "segments.required":
                effect = _sets(_required(old), _required(new))
            elif path == "columns.cluster" and None in (value, now[key]):
                effect = "stricter" if value is None else "looser"
            found.append(Change(label, _say(value), _say(now[key]), effect))
    # The order of the metrics is part of a policy's identity, although it changes no requirement.
    return found or [Change("Order of the metrics", "as before", "different", "other")]
