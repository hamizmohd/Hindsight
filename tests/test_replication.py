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
