"""A third action can camouflage an unsupported change inside a context."""

from dataclasses import replace

import numpy as np
import pytest

from hindsight.config import Columns, Metric, ReleasePolicy, Segments, Statistics
from hindsight.data import ArraySource, Batch, hash_ints
from hindsight.gate import Verdict, evaluate


def trial(kind, *, seed=772004, explored=False, batch_rows=16384):
    n = 50000
    rng = np.random.default_rng(seed)
    group = np.arange(n) < 500
    p = np.where(group & (not explored), 0.002, 1 / 3)
    action = np.where(rng.random(n) < p, 2, rng.integers(0, 2, n))
    if explored:
        rate = np.where(action == 2, 0.1, 0.2)
    else:
        rate = np.where(group & (action == 2), 0.40, 0.002)
    feature = group[:, None].astype(float)
    if kind == "ternary":
        feature[500::2] = 2
    named = kind == "segment"
    batch = Batch(
        np.empty((n, 0)) if named else feature,
        action,
        np.where(action == 2, p, (1 - p) / 2),
        (rng.random(n) < rate).astype(float)[:, None],
        np.tile([0.0, 0.0, 1.0], (n, 1)),
        hash_ints(np.arange(n)),
        group[:, None].astype(np.int64) if named else None,
        (("regular", "rare"),) if named else (),
    )
    policy = ReleasePolicy(
        name="Three choices",
        statistics=Statistics(candidate_budget=1),
        columns=Columns(features=() if named else ("context",)),
        segments=Segments(columns=("context",) if named else ()),
        metrics=(
            Metric(
                name="failures",
                role="primary",
                direction="decrease",
                min_improvement=-0.00297404,
            ),
        ),
    )
    return ArraySource(batch, batch_rows=batch_rows), policy


@pytest.mark.parametrize("kind", ["binary", "ternary", "segment"])
@pytest.mark.parametrize("rows", [400, 50000])
def test_no_support_cannot_be_hidden_by_two_other_choices(kind, rows):
    source, policy = trial(kind, batch_rows=rows)
    assert not np.any(source.data.action[:500] == 2)
    report = evaluate(source, policy)
    assert report.metric_outcomes == ("pass",)
    assert report.verdict is Verdict.INSUFFICIENT
    assert [c.name for c in report.checks if not c.passed] == ["Local action support"]
    assert ("context=rare" if kind == "segment" else "context=1") in report.summary
    assert "action '2'" in report.summary
    assert "approval_screen" not in report.to_dict()


@pytest.mark.parametrize("kind", ["binary", "ternary", "segment"])
def test_well_explored_improvement_still_approves(kind):
    source, policy = trial(kind, explored=True)
    assert evaluate(source, policy).verdict is Verdict.APPROVE


def test_small_group_needs_support_only_for_actions_it_relies_on():
    source, policy = trial("ternary")
    changed = source.data.candidate.copy()
    changed[:500] = (0.5, 0.5, 0.0)
    source = replace(source, data=replace(source.data, candidate=changed))
    assert not evaluate(source, policy).estimates.local_gap


def test_stricter_risk_budget_never_relaxes_local_support():
    source, policy = trial("binary")
    data = source.data
    # Only one logged choice for nine expected candidate choices in the rare slice.
    data.action[0] = 2
    data.propensity[0] = 0.002
    data.candidate[:500] = (0.491, 0.491, 0.018)
    raw = policy.model_dump()
    raw["evidence"]["max_unsupported_mass"] = 0.0001
    for alpha in (0.05, 0.005):
        raw["statistics"]["alpha"] = alpha
        gap = evaluate(source, ReleasePolicy.model_validate(raw)).estimates.local_gap
        assert "action '2'" in gap
