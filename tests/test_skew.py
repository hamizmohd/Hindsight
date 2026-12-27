"""A lucky log must not look certain. Each world here broke the promised 5% up to version 2.8.0."""

import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))

from stress import UP, Lists, Numbers, Pair, Single, count, money, yes

from hindsight.config import Metric, ReleasePolicy, Statistics
from hindsight.data import ArraySource
from hindsight.engine import estimate
from hindsight.skew import (
    Skew,
    amounts,
    clumping,
    excess,
    margin,
    outcome_skew,
    powers,
    weight_skew,
)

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


def both(w, y):
    """The factors for the verdict, with their evenness, and the strict ones."""
    far = y - y.mean(axis=0)
    shifted = excess(powers(w, far))
    apart = np.stack([np.abs(far).sum(axis=0), ((w - 1) ** 2 @ np.abs(far))])
    return amounts(powers(w, far)[0], shifted[2], apart), outcome_skew(
        powers(w, far)[0], shifted[2]
    )


@pytest.mark.parametrize("rate", [0.0005, 0.02, 0.4, 0.6, 0.98])
def test_yes_no_results_keep_the_strict_bound(rate):
    rng = np.random.default_rng(3)
    w, y = rng.exponential(size=20_000), (rng.random((20_000, 1)) < rate) * 7.0 + 1
    (up, down, even), strict = both(w, y)
    assert (up, down) == (pytest.approx(strict[0]), pytest.approx(strict[1]))
    assert even == pytest.approx(1)


def test_the_largest_cost_elsewhere_counts_less_than_a_typical_one_repeated():
    rng = np.random.default_rng(5)
    size = np.exp(1.5 * rng.normal(size=400_000))
    (up, _, even), strict = both(rng.exponential(size=len(size)), size[:, None])
    # For amounts x the milder factor is the root of E x^3 / E x, up to the distance from the mean.
    assert even[0, 0] < 0.3
    assert up[0] <= strict[0][0]
    # One user with 20 equal results is 20 times as bad. If the amounts differ, it is far less.
    one, none = np.ones(1), np.zeros(1)
    milder = Skew(up, none, one, 20 * one, one, even).slopes(5, 1, -1, 0)[0]
    assert milder < 0.5 * Skew(up, none, one, 20 * one, one).slopes(5, 1, -1, 0)[0]


def test_large_costs_seen_where_the_choice_changes_keep_their_full_weight():
    rng = np.random.default_rng(6)
    moved = rng.random(20_000) < 0.1
    w = np.where(moved, rng.exponential(size=20_000), 1.0)
    y = np.where(moved, np.exp(1.5 * rng.normal(size=20_000)), 0.0)
    (up, _, _), _ = both(w, y[:, None])
    far = y - np.average(y, weights=(w - 1) ** 2)
    third, second = (np.average(far**k, weights=(w - 1) ** 2) for k in (3, 2))
    assert up[0] >= third / second * (1 - 1e-9)


def test_the_extra_for_whole_counts_shrinks_when_amounts_differ():
    assert margin(1.65, 0.2, 0.1, 1.0) == margin(1.65, 0.2, 0.1)
    assert margin(1.65, 0.2, 0.1, 0.2) < margin(1.65, 0.2, 0.1)
    assert margin(2.5, 0.2, 0.1, 0.2) == margin(2.5, 0.2, 0.1)


@pytest.mark.parametrize(
    ("world", "least", "most"),
    [
        (Single(20_000, 0.1, money(0.05, 1.8), money(0.05, 1.8)), 0.5, 0.95),
        (Single(20_000, 0.1, money(0.05, 1.0), money(0.05, 1.0), per_user=40, alike=0.9), 0.4, 0.9),
        (Single(20_000, 0.1, yes(0.01), yes(0.01), per_user=20, alike=0.9), 1 - 1e-9, 1 + 1e-9),
    ],
    ids=["huge costs", "costs of active users", "failures"],
)
def test_only_the_distance_for_amounts_gets_shorter(world, least, most, monkeypatch):
    def distance(seed):
        data, policy = world.data(seed)
        effect = estimate(ArraySource(data, clustered=world.per_user > 1), policy).metrics[0].dr
        return effect.estimate - effect.low

    now = np.array([distance(seed) for seed in range(8)])
    strict = lambda rest, near, _: (*outcome_skew(rest, near), np.ones((2, rest.shape[1])))  # noqa: E731
    monkeypatch.setattr("hindsight.engine.amounts", strict)
    assert least <= np.median(now / [distance(seed) for seed in range(8)]) <= most
