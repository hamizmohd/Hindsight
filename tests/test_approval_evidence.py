"""Stress regressions for approval decisions with incomplete evidence."""

import json
import math
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
from confirmation import SAVING, randomized, run
from statistical_validation import CASES_TO_RUN

from hindsight.changes import changes
from hindsight.config import ReleasePolicy, rules_id
from hindsight.data import ArraySource
from hindsight.errors import ContractError
from hindsight.gate import Verdict, evaluate
from hindsight.service import _check_prior_approval
from hindsight.skew import tail_padding
from hindsight.store import Conflict


@pytest.mark.parametrize(
    "case,seed,was_approval",
    [
        ("60 costs", 94000002, True),
        ("360 costs", 94000006, True),
        ("rare revenue", 94000002, False),
        ("dominant", 94000010, False),
        ("balanced", 94000015, True),
    ],
)
def test_boundary_misses_are_now_covered(case, seed, was_approval):
    world, _ = CASES_TO_RUN[case]
    data, policy = world.data(seed)
    report = evaluate(ArraySource(data, clustered=case in ("dominant", "balanced")), policy)
    before = report.estimates.nominal[0]
    if was_approval:
        assert before.low > world.truth
    else:
        assert before.high < world.truth
    after = report.estimates.metrics[0].dr
    assert before.estimate == after.estimate
    assert after.low <= world.truth <= after.high
    assert report.verdict is Verdict.INSUFFICIENT
    assert report.decisions_needed is None


def test_missing_amount_stress_uses_excess_weight_and_allocated_risk():
    assert tail_padding(500, 0, 10000, 0.05) == 0
    assert tail_padding(500, 2, 10000, 0.05 / 3) == pytest.approx(0.1 * math.log(60))


def test_cost_losing_traffic_affects_the_upper_gain_bound():
    world, _ = CASES_TO_RUN["common saving"]
    batch, policy = world.data(94000006)
    estimates = evaluate(ArraySource(batch), policy).estimates
    before, after = estimates.nominal[0], estimates.metrics[0].dr
    # With 50/50 logging and a deterministic candidate, weights are 0 and 2.
    assert after.high > before.high
    assert after.high - before.high == pytest.approx(before.low - after.low)


def test_single_refund_does_not_disable_cost_protection():
    world, _ = CASES_TO_RUN["60 costs"]
    batch, policy = world.data(94000002)
    y = batch.outcomes.copy()
    y[np.flatnonzero((batch.action == 0) & (y[:, 0] == 0))[0], 0] = -0.01
    report = evaluate(ArraySource(replace(batch, outcomes=y)), policy)
    assert report.estimates.nominal[0].low > world.truth
    assert report.estimates.metrics[0].dr.low <= world.truth
    assert report.verdict is Verdict.INSUFFICIENT


def test_confirmation_logs_the_actual_marginal_probability():
    data = randomized(SAVING, 101000001, 10000)
    moved = data.candidate[:, 1] == 1.0
    assert moved.any() and (~moved).any()
    chance = np.where(moved, 0.525, 0.05)
    np.testing.assert_allclose(data.propensity, np.where(data.action, chance, 1 - chance))
    assert abs(data.action[moved].mean() - 0.525) < 0.05


def test_fresh_sample_can_confirm_savings_without_releasing_harm():
    original, fresh = 94000001, 101000001
    saved = run(("saving", original, fresh, 100000))
    assert saved[:2] == ("approve", True)
    assert run(("harm", original, fresh, 100000))[0] == "block"


@pytest.mark.parametrize(
    "case,seed,reason",
    [("small shift", 71000001, "amounts"), ("dominant", 71000005, "concentrated")],
)
def test_previously_approved_boundary_is_withheld(case, seed, reason):
    world, _ = CASES_TO_RUN[case]
    data, policy = world.data(seed)
    report = evaluate(ArraySource(data, clustered=case == "dominant"), policy)
    assert report.estimates.nominal[0].low > policy.metrics[0].min_improvement
    assert report.metric_outcomes == ("uncertain",)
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
    for stamp in (None, 1, True, 2, 3, 5):
        with pytest.raises(Conflict, match="fresh data"):
            _check_prior_approval(dict(report, approval_screen=stamp))
    report["warnings"] = [{"metric": "cost"}]
    with pytest.raises(Conflict, match="rarely logged"):
        _check_prior_approval(report)
    with pytest.raises(Conflict, match="rarely logged"):
        _check_prior_approval(dict(report, approval_screen=1))
    _check_prior_approval(dict(report, approval_screen=4))
