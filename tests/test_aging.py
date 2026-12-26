"""A model that reached everyone is watched against the users who kept the old one."""

import math

import numpy as np
import pytest

from hindsight import aging
from hindsight.aging import Period, spend, watch
from hindsight.errors import ContractError
from hindsight.rollout import ArmTotals, LiveMetric, RolloutPlan

PLAN = RolloutPlan()
HOLD = 0.05
CONV = (LiveMetric("converted", 1.0, 0.0),)


def arm(n, *events):
    sums = tuple(float(e) for e in events)
    return ArmTotals(n, sums, sums)


def period(new, old, units=40_000):
    """`new` and `old` are conversion rates."""
    c, t = round(units * (1 - HOLD)), round(units * HOLD)
    return Period(arm(c, round(c * new)), arm(t, round(t * old)))


GOOD, BAD, SAME = period(0.10, 0.05), period(0.05, 0.10), period(0.05, 0.05)


def words(*periods):
    health = watch(PLAN, CONV, periods, HOLD)
    return health.word, [p.word for p in health.periods]


def test_the_words():
    assert words(GOOD) == ("good", ["good"])
    assert words(BAD) == ("aged", ["aged"])
    assert words(SAME) == ("unclear", ["unclear"])
    assert "converted" in watch(PLAN, CONV, [BAD], HOLD).reason


def test_a_decline_is_seen_although_the_average_is_still_good():
    long_good = [GOOD] * 10
    total = [sum(p.candidate.total[0] for p in [*long_good, BAD])]
    assert total[0] / (11 * 38_000) > 0.09  # one long average would still look fine
    assert words(*long_good, BAD)[0] == "aged"


def test_only_recent_news_counts():
    assert words(BAD, SAME)[0] == "aged"
    assert words(BAD, SAME, SAME)[0] == "unclear"
    assert words(BAD, GOOD)[0] == "good"


def test_a_good_past_does_not_hide_a_weak_present():
    weaker = period(0.048, 0.05)
    assert words(GOOD, weaker) == ("unclear", ["good", "unclear"])
    assert "weaker" in watch(PLAN, CONV, [GOOD, weaker], HOLD).reason
    assert words(GOOD, period(0.052, 0.05))[0] == "good"
    assert words(GOOD, Period(arm(900, 40), arm(50, 5)))[0] == "good"  # too few to say anything


def test_the_budget_is_never_overspent():
    parts = [spend(0.05, k) for k in range(100_000)]
    assert sum(parts) < 0.05 and math.isclose(sum(parts), 0.05, rel_tol=1e-4)
    assert parts == sorted(parts, reverse=True)


def test_later_periods_need_more_evidence_and_the_docstring_says_how_much():
    def width(k):
        m = watch(PLAN, CONV, [SAME] * (k + 1), HOLD).periods[k].metrics[0]
        return m.high - m.estimate

    assert 1.4 < width(19) / width(0) < 1.8


def test_a_wrong_split_is_not_judged():
    lost = Period(arm(30_000, 1500), arm(2_000, 200))
    assert words(lost) == ("mismatch", ["mismatch"])
    assert "router" in watch(PLAN, CONV, [lost], HOLD).reason


def test_a_wrong_split_does_not_hide_harm():
    lost = Period(arm(30_000, 1500), arm(2_000, 200))
    fine = Period(arm(30_000, 3000), arm(2_000, 200))
    for periods in ([lost], [BAD, fine]):  # measured now, or in the period before
        health = watch(PLAN, CONV, periods, HOLD)
        assert health.word == "mismatch"
        assert "clearly worse than allowed: converted" in health.reason
    assert "clearly worse" not in watch(PLAN, CONV, [fine], HOLD).reason


def test_every_metric_must_be_good_and_one_bad_one_is_enough():
    two = (*CONV, LiveMetric("complained", -1.0, -0.01))
    c, t = 38_000, 2_000
    fine = Period(arm(c, 3800, 380), arm(t, 100, 20))
    harm = Period(arm(c, 3800, 3800), arm(t, 100, 20))
    assert watch(PLAN, two, [fine], HOLD).word == "good"
    health = watch(PLAN, two, [harm], HOLD)
    assert health.word == "aged"
    assert "aged: complained is now" in health.reason
    both = Period(arm(c, 1900, 3800), arm(t, 200, 20))
    assert "converted and complained are now" in watch(PLAN, two, [both], HOLD).reason


def test_a_few_units_say_nothing():
    assert words(Period(arm(0, 0), arm(0, 0))) == ("unclear", ["unclear"])
    assert words(Period(arm(90, 0), arm(5, 5))) == ("unclear", ["unclear"])


def test_a_period_is_full_by_its_smaller_arm():
    need = aging.period_units(PLAN)
    assert not aging.is_full(PLAN, 10**6, need - 1)
    assert aging.is_full(PLAN, 10**6, need)
    assert watch(PLAN, CONV, [GOOD], HOLD).periods[0].full


@pytest.mark.parametrize("holdback", [0, 0.0005, 0.51, 1, -0.1, math.nan, True, "0.1", None])
def test_a_wrong_holdback_is_refused(holdback):
    with pytest.raises(ContractError):
        watch(PLAN, CONV, [GOOD], holdback)


def test_nothing_to_judge():
    with pytest.raises(ContractError):
        watch(PLAN, CONV, [], HOLD)


def test_false_alarms_over_a_lifetime_and_a_decline_that_starts_late():
    """A small run of benchmarks/aging_calibration.py, looked at eight times in every period."""
    rng = np.random.default_rng(3)

    def aged(trials, later):
        hits = 0
        for _ in range(trials):
            for k in range(6):
                rate = 0.2 if k < 3 else later
                n = np.zeros(4)
                for _ in range(8):
                    old = rng.binomial(5_000, HOLD)
                    new = 5_000 - old
                    n += new, rng.binomial(new, rate), old, rng.binomial(old, 0.2)
                    p = Period(arm(int(n[0]), n[1]), arm(int(n[2]), n[3]))
                    if aging.judge_period(PLAN, CONV, p, k, HOLD).word == "aged":
                        break
                else:
                    continue
                hits += 1
                break
        return hits / trials

    assert aged(200, 0.2) <= 0.08  # 0.05, and three standard errors would allow 0.096
    assert aged(40, 0.12) >= 0.95
