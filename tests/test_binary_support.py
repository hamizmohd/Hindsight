"""Previously approved changes with little local support or repeated assignments."""

import math
from dataclasses import replace

import numpy as np
import pytest

from hindsight.config import Columns, Metric, ReleasePolicy, Statistics
from hindsight.data import ArraySource, Batch, hash_ints
from hindsight.gate import Verdict, evaluate
from hindsight.skew import BinaryExposure


def sparse(case, seed, feature):
    clustered = case == "customers"
    n = 40000 if clustered else 50000
    rng = np.random.default_rng(seed)
    user = np.arange(n) // (100 if clustered else 1)
    group = user < (5 if clustered else 500)
    chance, base, change = {
        "renewal": (0.02, 0.98, -0.13),
        "failure": (0.002, 0.002, 0.298),
        "customers": (0.5, 0.002, 0.498),
    }[case]
    p = np.where(group, chance, 0.5)
    action = (rng.random(int(user[-1]) + 1)[user] < p).astype(np.int64)
    rate = np.where(group, base + change * action, 0.003 if case == "renewal" else 0.002)
    y = (rng.random(n) < rate).astype(float)
    data = Batch(
        group[:, None].astype(float) if feature else np.empty((n, 0)),
        action,
        np.where(action, p, 1 - p),
        y[:, None],
        np.tile([0.0, 1.0], (n, 1)),
        hash_ints(user),
    )
    policy = ReleasePolicy(
        name="Sparse support",
        columns=Columns(cluster="customer" if clustered else None),
        statistics=Statistics(candidate_budget=1),
        metrics=(
            Metric(
                name="outcome",
                role="primary",
                direction="increase" if case == "renewal" else "decrease",
                min_improvement=-abs(change) * group.mean() * (1 - chance),
            ),
        ),
    )
    return ArraySource(data, clustered), policy


@pytest.mark.parametrize(
    "case,seed,feature",
    [
        ("renewal", 623000, True),
        ("failure", 623001, True),
        ("failure", 623001, False),
        ("customers", 623016, True),
        ("customers", 623016, False),
    ],
)
def test_pass_at_exact_harm_limit_needs_more_evidence(case, seed, feature):
    source, policy = sparse(case, seed, feature)
    report = evaluate(source, policy)
    assert report.estimates.metrics[0].dr.low > policy.metrics[0].min_improvement
    assert report.verdict is Verdict.INSUFFICIENT
    assert [c.name for c in report.checks if not c.passed] == ["Support for changed actions"]
    assert "approval_screen" not in report.to_dict()
    if source.clustered:
        assert report.estimates.assignment_size > 50
        assert "independent customers" in report.summary
    else:
        assert ("0.02" if case == "renewal" else "0.002") in report.summary


def test_no_rare_action_observed_still_exposes_the_candidate_shift():
    support = BinaryExposure()
    # 500 decisions, action A always logged despite a 1 in 500 chance of B.
    support.add(np.full(500, 0.998), np.zeros(500))
    assert support.allowance(0.05, 1) == pytest.approx(499)
    support.add(np.full(500, 0.5), np.ones(500))
    # One expected rare observation exhausts that context's entire shift.
    assert support.allowance(0.05, 1) == pytest.approx(499 - math.log(0.05) - 1)


def test_repeated_choices_are_not_automatically_one_customer_draw():
    source, policy = sparse("customers", 623016, False)
    data = source.data
    rng = np.random.default_rng(623017)
    action = rng.integers(2, size=len(data.action))
    y = (rng.random(len(action)) < 0.4 - 0.1 * action).astype(float)
    fresh = replace(data, action=action, outcomes=y[:, None])
    report = evaluate(ArraySource(fresh, clustered=True), policy)
    assert report.estimates.assignment_size < 3
    assert report.verdict is Verdict.APPROVE
