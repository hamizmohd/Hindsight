"""AI-simulated pilot using synthetic data. This is not a real customer deployment."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmarks.pilots.scenarios import ROUTER, SHOP, synthetic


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


def test_required_group_has_to_be_judged():
    result = synthetic(SHOP, "tiny", 431, 12000, strict=True)
    assert result["verdict"] == "insufficient_evidence"
    assert "device=tablet" in result["reason"]
