"""Stress regressions for approval decisions with incomplete evidence."""

import json
import math
import sys
from dataclasses import replace
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
from statistical_validation import CASES_TO_RUN

from hindsight.changes import changes
from hindsight.config import ReleasePolicy, rules_id
from hindsight.data import ArraySource
from hindsight.errors import ContractError
from hindsight.gate import Verdict, evaluate
from hindsight.service import _check_prior_approval
from hindsight.store import Conflict


@pytest.mark.parametrize(
    "case,seed,reason",
    [("small shift", 71000001, "amounts"), ("dominant", 71000005, "concentrated")],
)
def test_previously_approved_boundary_is_withheld(case, seed, reason):
    world, _ = CASES_TO_RUN[case]
    data, policy = world.data(seed)
    report = evaluate(ArraySource(data, clustered=case == "dominant"), policy)
    assert report.metric_outcomes == ("pass",)
    assert report.verdict is Verdict.INSUFFICIENT
    assert reason in report.summary


def test_rare_savings_still_approve_with_enough_relevant_events():
    world, _ = CASES_TO_RUN["rare saving"]
    data, policy = world.data(71000000)
    raw = policy.model_dump()
    raw["metrics"][0]["min_improvement"] = 0.0
    report = evaluate(ArraySource(data), ReleasePolicy.model_validate(raw))
    assert report.estimates.warnings
    assert report.verdict is Verdict.APPROVE


def test_cost_contract_is_checked_and_changes_rules():
    world, _ = CASES_TO_RUN["common saving"]
    data, policy = world.data(71000000)
    raw = policy.model_dump()
    metric = raw["metrics"][0]
    metric["min_improvement"] = 0.0
    plain = ReleasePolicy.model_validate(raw)
    metric["bounded_cost"] = {"maximum": 10000, "min_propensity": 0.5}
    bounded = ReleasePolicy.model_validate(raw)
    assert changes(plain, bounded)[0].effect == "stricter"
    assert changes(bounded, plain)[0].effect == "looser"
    with pytest.raises(ContractError, match="propensity"):
        evaluate(ArraySource(replace(data, propensity=data.propensity * 0.99)), bounded)
    with pytest.raises(ContractError, match="independent"):
        evaluate(ArraySource(data, clustered=True), bounded)
    assert evaluate(ArraySource(data), bounded).verdict is Verdict.INSUFFICIENT
    metric["bounded_cost"]["maximum"] = 0.001
    different = ReleasePolicy.model_validate(raw)
    assert rules_id(different) != rules_id(bounded)
    with pytest.raises(ContractError, match="maximum"):
        evaluate(ArraySource(data), different)
    metric["bounded_cost"] = {"maximum": 10000, "min_propensity": 0.6}
    with pytest.raises(ContractError, match="propensity"):
        evaluate(ArraySource(data), ReleasePolicy.model_validate(raw))
    raw["columns"]["cluster"] = "account"
    with pytest.raises(ValueError, match="independent"):
        ReleasePolicy.model_validate(raw)


def test_bounded_cost_margin_uses_the_allocated_one_sided_risk():
    world, _ = CASES_TO_RUN["common saving"]
    data, policy = world.data(71000000)
    raw = policy.model_dump()
    raw["statistics"]["candidate_budget"] = 3
    metric = raw["metrics"][0]
    metric["min_improvement"] = 0.0
    # Use a genuinely bounded cost and check the decision near the exact threshold.
    cost = data.outcomes.clip(max=1.0)
    source = ArraySource(replace(data, outcomes=cost))
    baseline = evaluate(source, ReleasePolicy.model_validate(raw))
    assert baseline.verdict is Verdict.APPROVE
    ips = baseline.estimates.metrics[0].ips.estimate
    cutoff = ips * 0.5 / math.sqrt(math.log(3 / 0.05) / (2 * world.n))
    assert cutoff > 1.01
    for scale, verdict in [(0.99, Verdict.APPROVE), (1.01, Verdict.INSUFFICIENT)]:
        metric["bounded_cost"] = {"maximum": cutoff * scale, "min_propensity": 0.5}
        report = evaluate(source, ReleasePolicy.model_validate(raw))
        assert report.verdict is verdict
        assert report.estimates.metrics == baseline.estimates.metrics
        checks = json.loads(json.dumps(report.to_dict(), allow_nan=False))["checks"]
        assert checks[-1]["passed"] is (verdict is Verdict.APPROVE)


def test_unscreened_approvals_need_a_new_evaluation_if_evidence_is_at_risk():
    report = {
        "policy": {"columns": {"cluster": "customer"}},
        "diagnostics": {"decisions": 10000, "busy_unit": 5000},
    }
    with pytest.raises(Conflict, match="concentrated"):
        _check_prior_approval(report)
    report["diagnostics"]["busy_unit"] = 10
    _check_prior_approval(report)
    report["warnings"] = [{"metric": "cost"}]
    with pytest.raises(Conflict, match="rarely logged"):
        _check_prior_approval(report)
    _check_prior_approval(dict(report, approval_screen=1))
