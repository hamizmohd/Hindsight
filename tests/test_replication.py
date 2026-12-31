"""A predeclared replication can veto a decision in either direction."""

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
from statistical_validation import CASES_TO_RUN

from hindsight.changes import changes
from hindsight.config import ReleasePolicy, load_policy, rules_id
from hindsight.data import ArraySource, FileSource
from hindsight.demo import write_demo
from hindsight.gate import Verdict, _Half, evaluate
from hindsight.preflight import check_log


def setup_case(case, seed=1234):
    world, limit = CASES_TO_RUN[case]
    batch, policy = world.data(seed)
    if limit is not None:
        target = policy.metrics[0].model_copy(update={"min_improvement": limit})
        policy = policy.model_copy(update={"metrics": (target,)})
    stats = policy.statistics.model_copy(update={"replicate": True})
    return (
        ArraySource(batch, clustered=case == "balanced"),
        policy,
        policy.model_copy(update={"statistics": stats}),
    )


def test_rules_and_unsupported_choices():
    _, old, new = setup_case("benefit")
    assert rules_id(old) != rules_id(new)
    assert tuple(changes(old, new)[0])[-1] == "stricter"
    with pytest.raises(ValueError, match="single-action"):
        ReleasePolicy.model_validate(
            {**new.model_dump(), "choice": {"kind": "list", "outcomes": "list"}}
        )


@pytest.mark.parametrize("case,expected", [("benefit", "approve"), ("harm", "block")])
def test_strong_decisions_and_empty_half(case, expected):
    source, old, new = setup_case(case)
    result = evaluate(source, new)
    assert result.verdict == expected
    assert result.checks[-1].passed
    assert result.estimates.metrics[0].dr == evaluate(source, old).estimates.metrics[0].dr
    one_side = ArraySource(replace(source.data, split_id=np.zeros_like(source.data.unit)))
    refused = evaluate(one_side, new)
    assert refused.verdict is Verdict.INSUFFICIENT
    assert "too few independent units" in refused.summary
    assert "approval_screen" not in refused.to_dict()
    assert evaluate(source, new, same_rules=False).verdict is Verdict.INSUFFICIENT


def test_cluster_split_disjoint_and_stable():
    source, _, _ = setup_case("balanced")

    def halves(size):
        return [
            set(
                np.concatenate(
                    [b.unit for b in _Half(replace(source, batch_rows=size), i).batches()]
                )
            )
            for i in (0, 1)
        ]

    a, b = halves(133)
    assert a and b and a.isdisjoint(b)
    assert a | b == set(source.data.unit)
    assert [a, b] == halves(8192)


def test_file_split_and_forecast(tmp_path):
    log, candidate, path = write_demo("better", tmp_path, 12000)
    raw = load_policy(path).model_dump()
    raw["columns"]["cluster"] = None
    raw["statistics"]["replicate"] = True
    policy = ReleasePolicy.model_validate(raw)
    source = FileSource(log, candidate, policy, rows=500)
    assert next(source.batches()).split_id is not None
    result = evaluate(source, policy)
    assert result.checks[-1].name == "Independent halves agree"
    assert any("full log only" in f["detail"] for f in check_log(log, policy)["findings"])


@pytest.mark.parametrize("mode", ["list", "number"])
def test_direct_weighted_paths_cannot_skip_replication(mode):
    from hindsight.continuous import judge_numbers
    from hindsight.errors import ContractError
    from hindsight.slates import judge_slates

    _, _, policy = setup_case("benefit")
    with pytest.raises(ContractError, match="single-action"):
        if mode == "list":
            judge_slates([], policy)
        else:
            judge_numbers([], policy, bandwidth=0.2, low=0, high=1)


def test_same_group_must_be_identifiable_in_every_sample():
    from hindsight.gate import _failures
    from hindsight.segments import OTHER, Group, GroupMetric

    source, old, _ = setup_case("benefit")
    report = evaluate(source, old)
    failed = GroupMetric("m0", -1, -1, -0.9, 0, "fail")
    groups = tuple(Group("device", label, 1000, 500, (failed,)) for label in (OTHER, "tablet"))
    report = replace(report, estimates=replace(report.estimates, segments=groups))
    assert _failures(report) == {("device", "tablet", "m0")}


def test_distinct_harms_do_not_add_up_to_a_replicated_block():
    source, _, policy = setup_case("harm")
    data = source.data
    side = ((data.unit >> np.uint64(38)) & np.uint64(1)).astype(bool)
    a = data.action.astype(float)
    outcomes = np.column_stack([np.where(side, a, 1 - a), np.where(side, 1 - a, a)])
    # Make each loss larger than the offsetting gain on the other half.
    outcomes[:, 0] *= np.where(side, 0.1, 1)
    outcomes[:, 1] *= np.where(side, 1, 0.1)
    guard = policy.metrics[0].model_copy(update={"name": "m1", "role": "guardrail"})
    policy = policy.model_copy(update={"metrics": (*policy.metrics, guard)})
    result = evaluate(ArraySource(replace(data, outcomes=outcomes)), policy)
    assert result.metric_outcomes == ("fail", "fail")
    assert result.summary.count("returned block") == 3
    assert result.verdict is Verdict.INSUFFICIENT
    assert "No single metric" in result.summary
