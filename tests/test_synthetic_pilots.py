"""AI-simulated pilot using synthetic data. This is not a real customer deployment."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmarks.pilots.scenarios import ROUTER, SAAS, SHOP, synthetic


def test_higher_average_can_hide_harm_to_tablet_users():
    result = synthetic(SHOP, "tablet", 431, 12000)
    assert result["metrics"]["converted"]["truth"] > 0
    group = next(g for g in result["groups"] if g["value"] == "tablet")
    assert group["truth"] == pytest.approx(-0.28 * 0.7)
    assert group["outcome"] == "fail"
    assert result["verdict"] == "block"


def test_routing_truth_is_independent_of_the_logged_actions():
    # Nearly all requests choose economy, versus a mixture costing 3.66.
    result = synthetic(ROUTER, "efficient", 431, 12000, share=0)
    cost = result["metrics"]["cost"]
    assert cost["truth"] == pytest.approx(
        3.66 - (1 + 5 * next(g["n"] for g in result["groups"] if g["value"] == "complex") / 12000)
    )
    assert cost["ips"] == pytest.approx(cost["truth"], abs=0.1)
    assert cost["ab"] == pytest.approx(cost["truth"], abs=0.1)
    assert result["verdict"] == "approve"


def test_control_copies_keep_mass_and_mixed_policy_scales_truth():
    result = synthetic(SHOP, "better", 431, 12000, controls=3, adoption=0.6, binary_scale=0.5)
    assert result["logger"] == pytest.approx([0.7 / 3] * 3 + [0.3])
    assert result["metrics"]["converted"]["truth"] == pytest.approx(0.16 * 0.7 * 0.6 * 0.5)


def test_control_copies_keep_the_same_missing_economy_feedback():
    original = synthetic(ROUTER, "feedback", 98765, 12000)
    split = synthetic(ROUTER, "feedback", 98765, 12000, controls=3)
    assert split["observed"] == original["observed"] < 12000
    assert split["bounded_cost"]["min_propensity"] == min(split["logger"])
    assert split["verdict"] == "insufficient_evidence"


def test_required_group_has_to_be_judged():
    result = synthetic(SHOP, "tiny", 431, 12000, strict=True)
    assert result["verdict"] == "insufficient_evidence"
    assert "device=tablet" in result["reason"]


@pytest.mark.parametrize("seed", [98765, 91000000])
def test_shop_requires_tablet_evidence_on_every_candidate(seed):
    for case in ("better", "tiny"):
        run = synthetic(SHOP, case, seed, 12000)
        assert run["strict"]
        assert run["verdict"] == run["expected"]
    assert "device=tablet" in run["reason"]
    diagnostic = synthetic(SHOP, "tiny", seed, 12000, strict=False)
    assert diagnostic["metrics"] == run["metrics"]
    assert diagnostic["verdict"] == diagnostic["expected"] == "insufficient_evidence"
    assert "device=tablet" in diagnostic["reason"] and "buckets" in diagnostic["reason"]


def test_identical_observations_require_external_cost_bounds():
    fixed, control, extreme = (
        synthetic(ROUTER, case, 98765, 12000)
        for case in ("efficient", "metered-control", "extreme")
    )
    assert fixed["verdict"] == "approve"
    assert control["verdict"] == extreme["verdict"] == "insufficient_evidence"
    assert control["rules_id"] == extreme["rules_id"]
    assert control["bounded_cost"] == extreme["bounded_cost"]
    assert control["failed_checks"] == extreme["failed_checks"] == ["Bounded cost improvement"]
    assert fixed["bounded_cost"]["maximum"] < control["bounded_cost"]["maximum"]
    for key in ("dr", "ips"):
        assert fixed["metrics"]["cost"][key] == control["metrics"]["cost"][key]
        assert control["metrics"]["cost"][key] == extreme["metrics"]["cost"][key]
    assert fixed["metrics"]["cost"]["truth"] == control["metrics"]["cost"]["truth"]
    assert not extreme["metrics"]["cost"]["covered"]


@pytest.mark.parametrize("seed", [98765, 91000000])
def test_dominant_customer_prevents_approval(seed):
    run = synthetic(SAAS, "dominant", seed, 12000)
    assert run["largest_user_share"] >= 0.75
    assert run["effective_users"] < 2
    assert run["verdict"] == "insufficient_evidence"
