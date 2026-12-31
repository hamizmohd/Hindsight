"""Judge several candidates on one log, and say which differences between them are real.

Candidates scored on the same decisions share most of their noise. Comparing them pair by pair on
the same buckets removes it, so two candidates can be told apart even when their separate intervals
overlap. All pairwise intervals share the error rate (Bonferroni).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from itertools import combinations
from typing import Any

import numpy as np

from .engine import Interval, _jackknife, _leave_one_out, around
from .errors import ContractError
from .gate import Report, Verdict
from .quantiles import t_ppf
from .skew import between, freedom

MAX_CANDIDATES = 20


@dataclass(frozen=True)
class Pair:
    first: str
    second: str
    metric: str
    difference: Interval  # first minus second; positive means the first is better
    better: str | None  # None when the log cannot tell them apart


@dataclass(frozen=True)
class Comparison:
    names: tuple[str, ...]
    reports: tuple[Report, ...]
    pairs: tuple[Pair, ...]
    recommended: str | None
    summary: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidates": [
                {"name": n, **r.to_dict()} for n, r in zip(self.names, self.reports, strict=True)
            ],
            "pairs": [asdict(p) for p in self.pairs],
            "recommended": self.recommended,
            "summary": self.summary,
        }


def compare(named: Sequence[tuple[str, Report]]) -> Comparison:
    """Compare finished reports. They must come from the same log and the same policy."""
    names, reports = tuple(n for n, _ in named), tuple(r for _, r in named)
    if not 2 <= len(named) <= MAX_CANDIDATES:
        raise ContractError(f"Compare 2 to {MAX_CANDIDATES} candidates at a time")
    if len(set(names)) != len(names):
        raise ContractError("Candidates need different names")
    policy = reports[0].policy
    first = reports[0].estimates.sums
    if first is None:
        raise ContractError("These reports do not support comparison")
    logged = [m.logged_mean for m in reports[0].estimates.metrics]
    for r in reports[1:]:
        other = r.estimates.sums
        same_log = other is not None and np.array_equal(first.count, other.count)
        same_log &= [m.logged_mean for m in r.estimates.metrics] == logged
        if not same_log or r.policy != policy:
            raise ContractError("Candidates must be judged on the same log with the same policy")

    j = next(i for i, m in enumerate(policy.metrics) if m.role == "primary")
    metric = policy.metrics[j]
    tests = len(named) * (len(named) - 1) // 2
    error = policy.statistics.alpha / (2 * tests)
    left_out = _leave_one_out(first.count)
    pairs = []
    for a, b in combinations(range(len(named)), 2):
        sums_a, sums_b = reports[a].estimates.sums, reports[b].estimates.sums
        if sums_a is None or sums_b is None:  # checked above; keeps the type checker honest
            continue
        gap = metric.sign * (sums_a.doubly_robust[:, j] - sums_b.doubly_robust[:, j])
        point = float(gap.sum() / first.count.sum())
        se = _jackknife(_leave_one_out(gap) / left_out)
        # A rarely tried candidate that was lucky would otherwise look better, and with certainty.
        n, skew = float(first.count.sum()), sums_a.skew.joined(sums_b.skew)
        square = (n * se) ** 2 / skew.together
        cells = sums_a.cell_weight, sums_b.cell_weight
        weights = between(*cells, (sums_a.largest, sums_b.largest), square)
        slopes = skew.slopes(weights, n, metric.sign, j, error)
        critical = t_ppf(
            1 - error, freedom(first.count, float(skew.together[j]), float(skew.weights[j]))
        )
        effect = around(point, critical, se, slopes)
        trusted = not policy.segments.stratified and all(
            c.passed for r in (reports[a], reports[b]) for c in r.checks
        )
        better = None
        if trusted and effect.low > 0:
            better = names[a]
        elif trusted and effect.high < 0:
            better = names[b]
        pairs.append(Pair(names[a], names[b], metric.name, effect, better))

    approved = [i for i, r in enumerate(reports) if r.verdict is Verdict.APPROVE]
    if policy.segments.stratified:
        return Comparison(
            names,
            reports,
            tuple(pairs),
            None,
            ("No candidate was approved. " if not approved else "")
            + "Pairwise differences describe the sampled proportions only. "
            "Deployment proportions are unknown, so no ranking is available.",
        )
    if not approved:
        return Comparison(names, reports, tuple(pairs), None, "No candidate was approved.")
    # The strongest guarantee, not the luckiest estimate.
    best = max(approved, key=lambda i: reports[i].estimates.metrics[j].dr.low)
    rivals = {names[i] for i in approved if i != best}
    beaten = {
        p.first if p.better == p.second else p.second for p in pairs if p.better == names[best]
    }
    tied = sorted(rivals - beaten)
    summary = f"{names[best]} has the strongest guaranteed improvement in {metric.name}."
    if tied:
        summary += f" The log cannot show it is better than: {', '.join(tied)}."
    elif rivals:
        summary += " It is confidently better than every other approved candidate."
    else:
        summary += " No other candidate was approved."
    return Comparison(names, reports, tuple(pairs), names[best], summary)
