"""Mandatory group evidence is opt-in and never converts a block to a refusal."""

import json
import shutil

import pytest
from test_kits import needs_node, node
from test_segments import PAGE, STATIC, grouped, harmed_world, policy_with, random_groups

from hindsight.changes import changes
from hindsight.config import ReleasePolicy, rules_id
from hindsight.data import ArraySource
from hindsight.gate import Verdict, evaluate
from hindsight.simulate import simulate, true_uplift


def require(policy, value="b", metric="converted"):
    raw = policy.model_dump()
    raw["segments"]["required"] = [{"column": "g", "value": value, "metrics": [metric]}]
    return ReleasePolicy.model_validate(raw)


@pytest.mark.parametrize("value,reason", [("b", "not judged"), ("c", "missing")])
def test_required_group_cannot_be_skipped(value, reason):
    n = 20000
    sim = grouped(simulate(n, 3, candidate_sharpness=2.0), random_groups(n, [98, 2], 1))
    p = policy_with()
    assert evaluate(ArraySource(sim.data), p).verdict is Verdict.APPROVE
    strict = require(p, value)
    assert rules_id(p) != rules_id(strict)
    assert changes(p, strict)[0].effect == "stricter"
    assert changes(strict, p)[0].effect == "looser"
    result = evaluate(ArraySource(sim.data), strict)
    assert result.verdict is Verdict.INSUFFICIENT
    assert f"g={value}" in result.summary and reason in result.summary
    assert evaluate(ArraySource(sim.data), require(p, "a")).verdict is Verdict.APPROVE


def test_required_uncertain_and_proven_harm():
    n = 12000
    sim = grouped(simulate(n, 3, candidate_sharpness=2.0), random_groups(n, [1, 1], 1))
    p = policy_with(limit=true_uplift(candidate_sharpness=2.0)[0])
    assert evaluate(ArraySource(sim.data), require(p)).verdict is Verdict.INSUFFICIENT
    assert (
        evaluate(ArraySource(harmed_world().data), require(policy_with(), "c")).verdict
        is Verdict.BLOCK
    )


@pytest.mark.parametrize(
    "value,metric",
    [("(other)", "converted"), ("(missing)", "converted"), ("b", "complained"), ("b", "unknown")],
)
def test_required_must_be_identifiable_and_have_a_limit(value, metric):
    with pytest.raises(ValueError, match="required"):
        require(policy_with(), value, metric)


def test_required_rejects_duplicates_and_undeclared_columns():
    raw = require(policy_with()).model_dump(mode="json")
    rules = raw["segments"]["required"]
    rules.append(rules[0].copy())
    with pytest.raises(ValueError, match="duplicate required"):
        ReleasePolicy.model_validate(raw)
    rules[1]["column"] = "undeclared"
    with pytest.raises(ValueError, match="single declared"):
        ReleasePolicy.model_validate(raw)


def test_required_never_inherits_the_pooled_verdict(monkeypatch):
    monkeypatch.setattr("hindsight.segments.MAX_VALUES", 1)
    n = 20000
    sim = grouped(simulate(n, 3, candidate_sharpness=2.0), random_groups(n, [60, 40], 1))
    report = evaluate(ArraySource(sim.data), require(policy_with()))
    assert report.verdict is Verdict.INSUFFICIENT
    assert "missing or pooled" in report.summary
    pooled = next(g for g in report.estimates.segments if g.value == "(other)")
    assert pooled.metrics[0].outcome == "pass"


@needs_node
def test_required_group_dashboard_guidance(tmp_path):
    n = 20000
    sim = grouped(simulate(n, 3, candidate_sharpness=2.0), random_groups(n, [98, 2], 1))
    report = evaluate(ArraySource(sim.data), require(policy_with(), "watch"))
    shutil.copytree(STATIC, tmp_path / "static")
    program = tmp_path / "report.mjs"
    program.write_text(
        PAGE
        + "\nconst { plainReason } = await import('./static/view-report.js');\n"
        + "const { nextSteps } = await import('./static/advice.js');\n"
        + f"const item = {{report: {json.dumps(report.to_dict())}}};\n"
        + "console.log(plainReason(item, []), nextSteps(item));\n",
        encoding="utf-8",
    )
    rendered = node(program)
    assert "g=watch" in rendered and "Check group labels" in rendered
