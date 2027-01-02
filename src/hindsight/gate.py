"""Turns estimates into a verdict. Refusing to answer is a first-class outcome."""

from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import asdict, dataclass, replace
from enum import StrEnum
from typing import Any

import numpy as np

from . import __version__
from .config import Metric, ReleasePolicy, Segments
from .data import Batch, FileSource, Source
from .drift import ContextDrift
from .engine import HIST_EDGES, Estimates, Interval, estimate
from .errors import ContractError, InsufficientUnits
from .quantiles import norm_ppf, t_ppf
from .segments import MIN_BUCKETS, MIN_EFFECTIVE_SAMPLE, OTHER, Group

Z_LIMIT = 4.0
MIN_EFFECTIVE_UNITS = 30
APPROVAL_SCREEN = 4
SAMPLE_NOTE = " Aggregate estimates describe the sampled proportions only."


class Verdict(StrEnum):
    APPROVE = "approve"
    BLOCK = "block"
    INSUFFICIENT = "insufficient_evidence"


@dataclass(frozen=True)
class Check:
    name: str
    passed: bool
    detail: str


@dataclass(frozen=True)
class Report:
    verdict: Verdict
    summary: str
    checks: tuple[Check, ...]
    metric_outcomes: tuple[str, ...]  # pass | fail | uncertain, aligned with policy.metrics
    decisions_needed: int | None
    estimates: Estimates
    policy: ReleasePolicy
    recent: ContextDrift | None = None

    def to_dict(self) -> dict[str, Any]:
        metrics = [
            {**m.model_dump(), "outcome": outcome, **asdict(e)}
            for m, outcome, e in zip(
                self.policy.metrics, self.metric_outcomes, self.estimates.metrics, strict=True
            )
        ]
        return {
            "version": __version__,
            "name": self.policy.name,
            "verdict": self.verdict.value,
            **({"approval_screen": APPROVAL_SCREEN} if self.verdict is Verdict.APPROVE else {}),
            "summary": self.summary,
            **(
                {"required_group_gaps": _unmet_groups(self.policy, self.estimates)}
                if self.policy.segments.required and self.verdict is Verdict.INSUFFICIENT
                else {}
            ),
            "decisions_needed": self.decisions_needed,
            "confidence": self.estimates.confidence,
            "metrics": metrics,
            "checks": [asdict(c) for c in self.checks],
            "warnings": None
            if self.estimates.warnings is None
            else [asdict(w) for w in self.estimates.warnings],
            "segments": [asdict(g) for g in self.estimates.segments],
            "sensitivity": asdict(self.estimates.sensitivity),
            "opinions": asdict(self.estimates.opinions) if self.estimates.opinions else None,
            "drift": {
                "over_time": self.estimates.temporal.to_dict() if self.estimates.temporal else None,
                "recent": self.recent.to_dict() if self.recent else None,
            },
            "diagnostics": {
                **asdict(self.estimates.diagnostics),
                "histogram_edges": HIST_EDGES.tolist(),
            },
            "policy": self.policy.model_dump(mode="json"),
        }


def _evidence_checks(
    est: Estimates,
    policy: ReleasePolicy,
    clustered: bool,
    previous_candidates: int,
    same_rules: bool,
) -> list[Check]:
    d, need = est.diagnostics, policy.evidence
    budget = policy.statistics.candidate_budget
    checks = [
        Check(
            "Enough decisions",
            d.decisions >= need.min_decisions,
            f"{d.decisions:,} logged decisions; {need.min_decisions:,} required.",
        ),
        Check(
            "Enough overlap",
            d.effective_sample >= need.min_effective_sample,
            f"The log is worth about {d.effective_sample:,.0f} decisions made by the candidate; "
            f"{need.min_effective_sample:,.0f} required.",
        ),
        Check(
            "No dominant decision",
            d.max_weight_share <= need.max_weight_share,
            f"The most influential decision carries {d.max_weight_share:.2%} of the evidence; "
            f"limit {need.max_weight_share:.2%}.",
        ),
        Check(
            "Candidate actions were tried",
            d.unsupported_mass <= need.max_unsupported_mass,
            f"{d.unsupported_mass:.2%} of the candidate's choices were never possible in the log"
            + (f" ({', '.join(d.unsupported_actions)})." if d.unsupported_actions else "."),
        ),
        Check(
            "Every metric was observed",
            min(d.events) >= need.min_events,
            f"The rarest metric has {min(d.events):,} informative events; {need.min_events} "
            "required. A guardrail that never fires proves nothing.",
        ),
        Check(
            "Weights balance",
            abs(d.mean_weight - 1) <= need.max_balance_gap or abs(d.mean_weight_z) <= 3,
            f"Average weight is {d.mean_weight:.5f}, expected 1. "
            f"Gap {abs(d.mean_weight - 1):.5g} ({abs(d.mean_weight_z):.3g} standard errors). "
            f"It must be at most {need.max_balance_gap:g} or within 3 standard errors. "
            "Sampling variation can cause imbalance. Check logged probabilities and action "
            "support before collecting fresh independent evidence.",
        ),
        Check(
            "Propensities match reality",
            not d.miscalibrated_actions,
            "Logged probabilities agree with how often actions were taken."
            if not d.miscalibrated_actions
            else "Actions taken more or less often than logged: "
            + ", ".join(f"{a} ({r:.2f}x)" for a, r in d.miscalibrated_actions[:5])
            + "."
            + (
                " If rules sometimes make an action impossible, set evidence.restricted_actions."
                if all(ratio < 1 for _, ratio in d.miscalibrated_actions)
                else ""
            ),
        ),
        Check(
            "Estimators agree",
            all(abs(m.disagreement_z) <= Z_LIMIT for m in est.metrics),
            "Two estimators with different weaknesses should reach compatible answers; largest gap "
            f"is {max(abs(m.disagreement_z) for m in est.metrics):.1f} standard errors.",
        ),
        Check(
            "Rules unchanged",
            same_rules,
            "This log has only been judged under these rules."
            if same_rules
            else "This log was first judged under different rules. Changing them after seeing a "
            "result breaks the promised error rate, so use a fresh log.",
        ),
        Check(
            "Candidate budget",
            previous_candidates < budget,
            f"Candidate {previous_candidates + 1} of {budget} allowed on this log. Trying many "
            "candidates on one log eventually passes a bad one by luck.",
        ),
    ]
    if policy.segments.stratified:
        expected = {rule.value for rule in policy.segments.required}
        observed = {g.value for g in est.segments}
        checks.append(
            Check(
                "Sampling strata match",
                not clustered and expected == observed,
                "Use independent samples from every declared group and no other groups. "
                "Aggregate estimates describe the sample mix only.",
            )
        )
    if clustered:
        checks.insert(
            1,
            Check(
                "Enough independent units",
                d.independent_units >= need.min_clusters and d.occupied_buckets >= 30,
                f"Decisions come from an estimated {d.independent_units:,} independent units. "
                f"{need.min_clusters:,} required.",
            ),
        )
    return checks


def _support_checks(est: Estimates, policy: ReleasePolicy, clustered: bool) -> list[Check]:
    """Explain insufficient support even when the interval itself is inconclusive."""
    checks = []
    d = est.diagnostics
    if clustered:
        effective = d.decisions / d.busy_unit
        if effective < MIN_EFFECTIVE_UNITS:
            checks.append(
                Check(
                    "Enough independent traffic",
                    False,
                    f"Traffic is concentrated in about {effective:.1f} equally sized units "
                    "by effective count. Collect traffic from more independent customers "
                    f"until the effective count reaches at least {MIN_EFFECTIVE_UNITS}.",
                )
            )
    sparse = [policy.metrics[i].name for i in est.sparse_amounts]
    if sparse:
        checks.append(
            Check(
                "Enough amounts on preferred actions",
                False,
                f"Too few amounts for {', '.join(sparse)} on actions receiving more than 10% "
                f"of the estimated shift in total. Collect at least {policy.evidence.min_events} "
                "informative amounts per such action where its probability increases. "
                "Plan a fresh randomized sample in the affected contexts before collecting data.",
            )
        )
    return checks


def _approval_checks(est: Estimates, policy: ReleasePolicy, clustered: bool) -> list[Check]:
    checks = _support_checks(est, policy, clustered)
    if est.local_gap:
        checks.append(Check("Local action support", False, est.local_gap))
    # A declared limit needs at least a measurable group. A point estimate
    # from a handful of units cannot rule out harm, even when it looks good.
    gaps = [
        f"{g.column}={g.value} ({g.occupied_buckets} buckets) "
        f"with {g.effective_sample:.2f} effective decisions"
        for g in est.segments
        if (g.occupied_buckets < MIN_BUCKETS or g.effective_sample < MIN_EFFECTIVE_SAMPLE)
        and any(m.limit is not None for m in g.metrics)
    ]
    if gaps:
        checks.append(
            Check(
                "Group coverage",
                False,
                f"Too few independent observations for {', '.join(gaps)}. "
                f"Collect fresh independent units until each group with a limit occupies "
                f"at least {MIN_BUCKETS} buckets and has at least "
                f"{MIN_EFFECTIVE_SAMPLE:g} effective decisions under the candidate.",
            )
        )
    for j, (metric, result) in enumerate(zip(policy.metrics, est.metrics, strict=True)):
        if est.binary_allowance and (allowance := est.binary_allowance[j]):
            lower = result.dr.low - allowance
            if lower <= metric.min_improvement:
                checks.append(
                    Check(
                        "Support for changed actions",
                        False,
                        f"Missed adverse outcomes could reduce the lower improvement for "
                        f"{metric.name} by {allowance:.6g} to {lower:.6g}, at or below "
                        f"{metric.min_improvement:g}. Check contexts with logging probability "
                        f"near {est.exposed_propensity:.4g} for the action or alternatives "
                        "gaining traffic. "
                        + (
                            f"About {est.assignment_size:.1f} decisions move together. "
                            "Collect evidence from more independent customers."
                            if clustered
                            else "Collect fresh randomized observations in these contexts."
                        ),
                    )
                )
        bound = metric.bounded_cost
        if bound is None:
            continue
        # X = cost * (1 - candidate/logged) lies in [B*(1-1/p), B].
        # For independent decisions Hoeffding therefore uses range B/p.
        margin = (bound.maximum / bound.min_propensity) * math.sqrt(
            -math.log(policy.statistics.effective_alpha) / (2 * est.diagnostics.decisions)
        )
        lower = result.ips.estimate - margin
        checks.append(
            Check(
                "Bounded cost improvement",
                bool(lower > metric.min_improvement),
                f"{metric.name} has a conservative lower improvement bound of {lower:.6g}. "
                f"It must exceed {metric.min_improvement:g}. Verify the cost ceiling and logging "
                "floor independently. Collect more decisions if the bound is too wide.",
            )
        )
    return checks


def _approval(
    checks: list[Check], est: Estimates, policy: ReleasePolicy, clustered: bool
) -> tuple[Verdict, str]:
    extra = _approval_checks(est, policy, clustered)
    checks.extend(extra)
    if gaps := [check.detail for check in extra if not check.passed]:
        return Verdict.INSUFFICIENT, "Approval withheld. " + " ".join(gaps)
    return Verdict.APPROVE, PASSED


def _outcome(metric: Metric, effect: Interval) -> str:
    if effect.low > metric.min_improvement:
        return "pass"
    if effect.high < metric.min_improvement:
        return "fail"
    return "uncertain"


def _decisions_needed(policy: ReleasePolicy, est: Estimates, outcomes: list[str]) -> int | None:
    """Log size giving 80% power if the current estimates are the truth."""
    alpha = policy.statistics.effective_alpha
    z = norm_ppf(1 - alpha) + norm_ppf(0.8)
    critical = t_ppf(1 - alpha, est.diagnostics.occupied_buckets - 1)
    worst = 0.0
    for metric, m, outcome in zip(policy.metrics, est.metrics, outcomes, strict=True):
        if outcome != "uncertain":
            continue
        margin = m.dr.estimate - metric.min_improvement
        if margin <= 0:
            return None
        usual = critical * m.dr.se
        wider = (m.dr.estimate - m.dr.low) / usual if usual > 0 else 1.0  # see skew.py
        worst = max(worst, est.diagnostics.decisions * (z * m.dr.se * wider / margin) ** 2)
    if not worst or worst > 1e12:
        return None
    return max(math.ceil(worst), est.diagnostics.decisions + 1)


def _named(groups: tuple[Group, ...], outcome: str) -> list[str]:
    """The groups with a limit on a metric that ended like this, each with those metrics."""
    out = []
    for g in groups:
        names = [m.name for m in g.metrics if m.limit is not None and m.outcome == outcome]
        if names:
            out.append(f"{g.column}={g.value} ({', '.join(names)})")
    return out


def _group_note(policy: ReleasePolicy, est: Estimates) -> str:
    """What the group limits could not establish. Silence would read as 'every group is fine'."""
    if all(m.segment_min_improvement is None for m in policy.metrics):
        return ""
    judged = [
        g
        for g in est.segments
        if any(m.limit is not None and m.outcome != "not_judged" for m in g.metrics)
    ]
    unproven, skipped = _named(est.segments, "uncertain"), _named(est.segments, "not_judged")
    note = ""
    if unproven:
        note = f" {len(unproven)} of {len(judged)} judged groups are unproven: "
        note += f"{', '.join(unproven)}."
    if skipped:
        note += f" {len(skipped)} of {len(est.segments)} groups lack the evidence to be judged in "
        note += f"full: {', '.join(skipped)}."
    return note


def _unmet_groups(policy: ReleasePolicy, est: Estimates) -> list[str]:
    """Require positive evidence using the existing multiplicity-adjusted group tests."""
    outcomes = {(g.column, g.value, m.name): m.outcome for g in est.segments for m in g.metrics}
    unmet = []
    for rule in policy.segments.required:
        for metric in rule.metrics:
            outcome = outcomes.get((rule.column, rule.value, metric), "missing or pooled")
            if outcome != "pass":
                reason = outcome.replace("_", " ")
                unmet.append(f"{rule.column}={rule.value} ({metric}, {reason})")
    return unmet


def _look_harmed(est: Estimates) -> list[str]:
    """Groups that look clearly worse than their limit, although that is not proven."""
    return [
        f"{g.column}={g.value} ({m.name})" for g in est.segments for m in g.metrics if m.suspect
    ]


def _drift(est: Estimates, recent: ContextDrift | None) -> tuple[list[str], list[str]]:
    """Reasons to withhold approval, and warnings.

    Not evidence checks: the estimates remain right for the period the log covers. The question is
    whether that period still describes the traffic the candidate would meet.
    """
    metrics = est.temporal.metrics if est.temporal else ()
    stale = [m.finding for m in metrics if m.outcome == "gone"]
    notes = [m.finding for m in metrics if m.outcome in ("faded", "varies")]
    if recent and recent.level in ("major", "not_judged"):
        stale.extend(recent.findings or recent.notes)
    elif recent and recent.level == "moderate":
        notes.extend(recent.findings)
    return stale, notes


PASSED = "The candidate meets every requirement with the confidence this policy demands."
PASSED_WITH_GAPS = "Overall requirements passed. Safety remains unproven for some groups."


def _single(
    source: Source,
    policy: ReleasePolicy,
    previous_candidates: int = 0,
    same_rules: bool = True,
    recent: ContextDrift | None = None,
) -> Report:
    est = estimate(source, policy)
    checks = _evidence_checks(est, policy, source.clustered, previous_candidates, same_rules)
    outcomes = [_outcome(p, m.dr) for p, m in zip(policy.metrics, est.metrics, strict=True)]
    failed_checks = [c.name for c in checks if not c.passed]
    failed = [p.name for p, o in zip(policy.metrics, outcomes, strict=True) if o == "fail"]
    unsure = [p.name for p, o in zip(policy.metrics, outcomes, strict=True) if o == "uncertain"]
    needed = None
    harmed = [
        f"{g.column}={g.value} ({m.name})"
        for g in est.segments
        for m in g.metrics
        if m.outcome == "fail"
    ]

    if failed_checks:
        verdict = Verdict.INSUFFICIENT
        summary = f"This log cannot judge the candidate. Failed: {', '.join(failed_checks)}."
    elif failed or harmed:
        verdict = Verdict.BLOCK
        parts = []
        if failed:
            parts.append(f"The candidate would miss its requirement on: {', '.join(failed)}.")
        if harmed:
            named = ", ".join(harmed[:5])
            if len(harmed) > 5:
                named += f" and {len(harmed) - 5} more"
            parts.append(f"It would harm a group beyond the allowed limit: {named}.")
        summary = " ".join(parts)
    elif unmet := _unmet_groups(policy, est):
        verdict = Verdict.INSUFFICIENT
        summary = (
            f"Required group evidence is incomplete for {', '.join(unmet)}. "
            "Verify group labels and collect fresh independent observations with enough "
            "events and action coverage in each required group."
        )
    elif unsure and (gaps := _support_checks(est, policy, source.clustered)):
        checks.extend(gaps)
        verdict = Verdict.INSUFFICIENT
        summary = "Approval withheld. " + " ".join(check.detail for check in gaps)
    elif (
        unsure
        and est.nominal
        and any(
            outcome == "uncertain" and _outcome(metric, before) != "uncertain"
            for outcome, metric, before in zip(outcomes, policy.metrics, est.nominal, strict=True)
        )
    ):
        verdict = Verdict.INSUFFICIENT
        summary = (
            f"Uncertainty about {', '.join(unsure)} crosses the limit after accounting "
            "for large amounts or concentrated traffic. Use fresh independent observations "
            "to check the effect before deciding."
        )
    elif unsure:
        verdict = Verdict.INSUFFICIENT
        if not policy.statistics.replicate and not policy.segments.stratified:
            needed = _decisions_needed(policy, est, outcomes)
        summary = f"The evidence is too weak to decide on: {', '.join(unsure)}."
        summary += (
            f" About {needed:,} decisions would probably settle it."
            if needed
            else " Each sampling stratum must independently pass."
            if policy.segments.stratified
            else " Both independent halves must also pass."
            if policy.statistics.replicate
            else " Collecting more data is unlikely to lead to approval."
        )
    elif doubtful := _look_harmed(est):
        verdict = Verdict.INSUFFICIENT
        summary = (
            "It passed on average, but some groups look clearly worse than their limit allows: "
            f"{', '.join(doubtful)}. This is not proven, and it cannot be ruled out."
        )
    else:
        verdict, summary = _approval(checks, est, policy, source.clustered)
    note = _group_note(policy, est)
    if note and verdict is Verdict.APPROVE:
        summary = PASSED_WITH_GAPS
    summary += note
    stale, notes = _drift(est, recent)
    if stale and verdict is Verdict.APPROVE:
        verdict = Verdict.INSUFFICIENT
        summary = "It passed on this log, but the log may no longer describe today's traffic. "
        summary += " ".join(stale) + note
    elif stale or notes:
        summary += " " + " ".join(stale + notes)
    if policy.segments.stratified:
        summary += SAMPLE_NOTE
    return Report(verdict, summary, tuple(checks), tuple(outcomes), needed, est, policy, recent)


@dataclass(frozen=True)
class _Half:
    source: Source
    side: int

    @property
    def actions(self) -> tuple[str, ...]:
        return self.source.actions

    @property
    def clustered(self) -> bool:
        return self.source.clustered

    def batches(self) -> Iterator[Batch]:
        for b in self.source.batches():
            # Bit 38 of the unit hash is separate from both skew cells and
            # cardinality bits. Keep whole clusters and the original time order.
            if isinstance(self.source, FileSource) and not self.clustered and b.split_id is None:
                raise ContractError("Create the file source with the replication policy")
            key = b.unit if self.clustered or b.split_id is None else b.split_id
            take = ((key >> np.uint64(38)) & np.uint64(1)) == self.side
            if take.any():
                yield Batch(
                    b.features[take],
                    b.action[take],
                    b.propensity[take],
                    b.outcomes[take],
                    b.candidate[take],
                    b.unit[take],
                    None if b.segments is None else b.segments[take],
                    b.segment_values,
                    None if b.split_id is None else b.split_id[take],
                )


@dataclass(frozen=True)
class _Stratum:
    source: Source
    label: str
    clustered: bool = False

    @property
    def actions(self) -> tuple[str, ...]:
        return self.source.actions

    def batches(self) -> Iterator[Batch]:
        for b in self.source.batches():
            if b.segments is None:
                raise ContractError("Missing sampling stratum")
            labels = b.segment_values[0]
            if self.label not in labels:
                continue
            take = b.segments[:, 0] == labels.index(self.label)
            if take.any():
                yield Batch(
                    b.features[take],
                    b.action[take],
                    b.propensity[take],
                    b.outcomes[take],
                    b.candidate[take],
                    b.unit[take],
                    split_id=None if b.split_id is None else b.split_id[take],
                )


def _explain_part(part: Report) -> str:
    details = [c.detail for c in part.checks if not c.passed]
    return " ".join([part.summary.removesuffix(SAMPLE_NOTE), *details])


def _confirm_strata(source: Source, full: Report) -> Report:
    """Never borrow fitted outcomes, tail protection or action support across strata."""
    metrics = tuple(
        m.model_copy(
            update={
                "min_improvement": m.segment_min_improvement,
                "segment_min_improvement": None,
            }
        )
        for m in full.policy.metrics
    )
    separate = full.policy.model_copy(update={"segments": Segments(), "metrics": metrics})
    checks = []
    for group in full.estimates.segments:
        part = evaluate(_Stratum(source, group.value), separate)
        checks.append(
            Check(
                "Within-stratum confirmation",
                part.verdict is Verdict.APPROVE,
                f"{group.column}={group.value}. {_explain_part(part)}",
            )
        )
    if gaps := [c.detail for c in checks if not c.passed]:
        return replace(
            full,
            checks=(*full.checks, *checks),
            verdict=Verdict.INSUFFICIENT,
            summary="Approval withheld. " + " ".join(gaps) + SAMPLE_NOTE,
        )
    return replace(full, checks=(*full.checks, *checks))


def _failures(report: Report) -> set[tuple[str, ...]]:
    failures = {
        (metric.name,)
        for metric, outcome in zip(report.policy.metrics, report.metric_outcomes, strict=True)
        if outcome == "fail"
    }
    return failures | {
        (g.column, g.value, m.name)
        for g in report.estimates.segments
        for m in g.metrics
        # Pool membership is selected by frequency separately in each half.
        if m.outcome == "fail" and g.value != OTHER
    }


def evaluate(
    source: Source,
    policy: ReleasePolicy,
    previous_candidates: int = 0,
    same_rules: bool = True,
    recent: ContextDrift | None = None,
) -> Report:
    """Optionally require the full verdict to recur in two disjoint samples."""
    if policy.statistics.replicate and policy.columns.cluster and not source.clustered:
        raise ContractError("Replicated customer decisions need a clustered source")
    full = _single(source, policy, previous_candidates, same_rules, recent)
    if policy.segments.stratified and full.verdict is Verdict.APPROVE:
        full = _confirm_strata(source, full)
    if not policy.statistics.replicate or full.verdict is Verdict.INSUFFICIENT:
        return full

    common = _failures(full)
    details = []
    agreed = True
    for side in (0, 1):
        try:
            part = _single(_Half(source, side), policy, previous_candidates, same_rules, recent)
        except InsufficientUnits:
            details.append(f"Half {side + 1} has too few independent units.")
            agreed = False
            continue
        details.append(
            f"Half {side + 1} ({part.estimates.diagnostics.decisions:,} decisions) "
            f"returned {part.verdict.value}."
            + (f" {_explain_part(part)}" if part.verdict is not full.verdict else "")
        )
        agreed &= part.verdict is full.verdict
        common.intersection_update(_failures(part))
    if full.verdict is Verdict.BLOCK and not common:
        agreed = False
        details.append("No single metric or group violation was confirmed throughout.")
    if agreed and common:
        witness = " / ".join(min(common))
        details.append(f"Confirmed violation in both halves for {witness}.")
    detail = f"Full log returned {full.verdict.value}. " + " ".join(details)
    check = Check("Independent halves agree", agreed, detail)
    summary = full.summary
    if not agreed:
        summary = "Decision withheld. " + detail + " Do not deploy."
        if policy.segments.stratified:
            summary += SAMPLE_NOTE
    elif common:
        summary = details[-1] + " Full log findings follow. " + full.summary
    checks = (*full.checks, check)
    if agreed and source.clustered and full.verdict is Verdict.APPROVE:
        # Both fits use the same model family. Require corroboration from
        # the unnormalized, model-free estimator on the full sample.
        for metric, result in zip(policy.metrics, full.estimates.metrics, strict=True):
            lower = result.ips.low
            checks += (
                Check(
                    "Clustered IPS confirmation",
                    bool(lower > metric.min_improvement),
                    f"{metric.name} has a raw inverse-propensity lower bound of {lower:.6g}. "
                    f"It must exceed {metric.min_improvement:g}. "
                    "Collect more independent customers if uncertain.",
                ),
            )
        if gaps := [c.detail for c in checks if not c.passed]:
            agreed = False
            summary = "Approval withheld. " + " ".join(gaps)
    return replace(
        full,
        checks=checks,
        verdict=full.verdict if agreed else Verdict.INSUFFICIENT,
        summary=summary,
    )
