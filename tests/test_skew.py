"""A lucky log must not look certain. Each world here broke the promised 5% up to version 2.8.0."""

import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))

from stress import UP, Corner, Lists, Numbers, Pair, Single, count, money, yes

from hindsight.config import Metric, ReleasePolicy, Statistics
from hindsight.data import ArraySource
from hindsight.engine import estimate
from hindsight.skew import clumping, excess, margin, outcome_skew, powers, weight_skew

LOGS = 120
# world, which kind of answer is wrong. In brackets: how often 2.8.0 gave it in 120 logs.
WORLDS = {
    # 10% of the decisions move to an action that was logged 4% of the time. (13%)
    "part of the traffic moves": (Single(8_000, 0.04, yes(0.003), yes(0.05), moved=0.1), 0),
    # A user has 40 decisions, and most of them fail together. (9%)
    "users fail as a whole": (
        Single(8_000, 0.1, yes(0.01), yes(0.03), per_user=40, alike=0.9),
        0,
    ),
    "failures are counted": (Single(10_000, 0.06, count(0.003), count(0.013)), 0),
    "a rare cost": (Single(10_000, 0.06, money(0.01, 1.0), money(0.02, 1.0)), 0),
    # An unlucky log of a model without any harm.
    "a rare conversion": (Single(10_000, 0.06, yes(0.013), yes(0.013), UP), 1),
    "compare, part of the traffic": (Pair(12_000, (0.05, 0.5), yes(0.03), moved=0.2), 0),
    "one position of a list": (
        Lists(8_000, 0.05, yes(0.003), yes(0.05), changed=1, moved=0.1),
        0,
    ),
    "a cost for each price": (Numbers(8_000, 5.0, money(0.05, 1.0)), 0),
    # Harm in 1% of the decisions, where the action was logged 1% of the time. (2.9.0: 28%)
    "harm in a corner": (Corner(0.01, n=25_000, share=0.02), 0),
    "harm in a corner that no feature shows": (Corner(0.02, known=False), 0),
    "sales in a corner": (Corner(0.02, direction=UP), 1),
}


@pytest.mark.parametrize("name", WORLDS)
def test_at_the_limit_at_most_5_percent_are_wrong(name):
    world, wrong = WORLDS[name]
    assert sum(world.run(seed)[wrong] for seed in range(LOGS)) <= 0.05 * LOGS


def test_many_groups_without_harm_do_not_block():
    # 25 groups in which nothing changes. 2.8.0 blocked 99% of such logs.
    world = Single(30_000, 0.1, yes(0.01), yes(0.01), UP, groups=25)
    assert not any(world.run(seed)[1] for seed in range(12))


def test_the_same_range_decides_and_is_shown_first():
    data, _ = Single(10_000, 0.06, yes(0.003), yes(0.013)).data(1)
    policy = ReleasePolicy(
        name="rare",
        metrics=(Metric(name="m", role="primary", direction="decrease", min_improvement=-0.01),),
        statistics=Statistics(candidate_budget=1),
    )
    est = estimate(ArraySource(data), policy)
    decides, first = est.metrics[0].dr, est.opinions.opinions[0]
    assert (first.low, first.high) == pytest.approx((decides.low, decides.high))
    assert decides.low < est.metrics[0].dr.estimate - 1.7 * decides.se


@pytest.mark.parametrize("alpha", [0.1, 0.05, 0.025, 0.001])
def test_the_margin_agrees_with_the_exact_limits_of_a_rare_count(alpha):
    """If x failures were seen, how likely are x or fewer when the true number is at the bound?"""
    z = stats.norm.ppf(1 - alpha)
    seen = np.arange(300)
    bound = [x + margin(z, x**0.5, 1.0) for x in seen]
    assert max(stats.poisson.cdf(seen, bound)) <= alpha


def test_the_margin_without_skew_is_the_usual_one():
    assert margin(1.65, 0.2, 0.0) == pytest.approx(0.33)
    assert margin(1.65, 0.2, -5.0) == pytest.approx(0.33)
    assert margin(1.65, 0.2, 0.01) > 0.33


def test_each_factor_against_a_direct_calculation():
    rng = np.random.default_rng(4)
    w, y = rng.exponential(size=500), rng.exponential(size=(500, 2)) * [1, -30] + [0, 1000]
    table = powers(w, y - 5)
    shifted = excess(table)
    up, down = outcome_skew(table[0], shifted[2])

    assert weight_skew(shifted[:, 0, 0]) == pytest.approx(
        ((w - 1) ** 3).sum() / ((w - 1) ** 2).sum()
    )
    for m in range(2):
        found = []
        for weights in (None, (w - 1) ** 2):
            far = y[:, m] - np.average(y[:, m], weights=weights)
            third, second = (np.average(far**k, weights=weights) for k in (3, 2))
            found.append(third / second)
        assert up[m] == pytest.approx(max(0, *found), rel=1e-6)
        assert down[m] == pytest.approx(max(0, -min(found)), rel=1e-6)

    # Every value five times, always in the same bucket.
    values = np.repeat(rng.normal(size=(40, 1)), 5, axis=0)
    sums = values.reshape(40, 5).sum(axis=1, keepdims=True)
    found = clumping(sums, np.full(40, 5.0), (values**2).sum(axis=0))
    assert found[0] == pytest.approx(5 * 40 / 39)


def test_a_candidate_that_repeats_the_log_leaves_only_rounding():
    table = powers(np.full(4000, 1.3), np.ones((4000, 1)))
    shifted = excess(table * (1 / 1.3) ** np.arange(4)[:, None, None])
    assert weight_skew(shifted[:, 0, 0]) == 0
    assert np.all(shifted[2:] == 0)
