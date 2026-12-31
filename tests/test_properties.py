"""Rules that must hold for every log, checked on logs that Hypothesis makes up.

Two rules sound right and do not hold, on purpose:

* **Row order** matters a little when the policy names no user column. Rows are then put into groups
  by their position, and other groups give a slightly different standard error. It also matters a
  little for logs of more than one batch, where the first one sets the scale of the features. With a
  user column and one batch, the order changes nothing.
* **A smaller alpha** can lift a block because of a harmed group. Calling a group harmed needs proof
  too, and a smaller alpha asks for more of it. The same holds for naming more groups. What can
  never happen is that a stricter limit, or a smaller alpha without groups, leads to an approval.
"""

from dataclasses import replace

import numpy as np
import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from hindsight.compare import compare
from hindsight.config import Evidence, Metric, ReleasePolicy, Segments, Statistics
from hindsight.continuous import NumberBatch, bandwidth_for, judge_numbers
from hindsight.data import ArraySource, Batch, hash_ints
from hindsight.engine import estimate
from hindsight.gate import Verdict, evaluate
from hindsight.slates import SlateBatch, judge_slates

settings.register_profile("repeatable", max_examples=40, deadline=None, derandomize=True)
settings.load_profile("repeatable")

EASY = Evidence(
    min_decisions=100,
    min_clusters=30,
    min_effective_sample=30,
    max_weight_share=1,
    min_events=5,
    max_calibration_error=1,
    max_balance_gap=0.05,
)
SEEDS = st.integers(0, 2**32 - 1)
KINDS = st.sampled_from(["yes/no", "count", "money"])
DIRECTIONS = st.sampled_from(["increase", "decrease"])
SLACK = st.floats(-4, 1)  # how many standard errors the limit lies above the estimate


def outcomes(rng, kind, n):
    happened = rng.random(n) < rng.choice([0.02, 0.2, 0.7, 0.97])
    if kind == "yes/no":
        return happened.astype(float)
    size = rng.integers(1, 4, n) if kind == "count" else np.exp(rng.normal(size=n))
    return happened * size


def make_log(seed, kinds=("yes/no", "money"), groups=0):
    """Any world: several actions, unequal chances, users with several decisions."""
    rng = np.random.default_rng(seed)
    n, k = int(rng.integers(400, 1500)), int(rng.integers(2, 5))
    chance = 0.05 + rng.dirichlet(np.ones(k), n)
    chance /= chance.sum(axis=1, keepdims=True)
    action = np.minimum((chance.cumsum(axis=1) < rng.random((n, 1))).sum(axis=1), k - 1)
    wanted = rng.dirichlet(np.ones(k)) + 0.01
    share = rng.choice([0.1, 0.5, 1.0])
    moves = rng.random((n, 1)) < share
    return Batch(
        rng.normal(size=(n, 2)),
        action,
        chance[np.arange(n), action],
        np.column_stack([outcomes(rng, kind, n) for kind in kinds]),
        np.where(moves, wanted / wanted.sum(), chance),
        hash_ints(rng.integers(n // int(rng.integers(1, 4)), size=n)),
        rng.integers(groups, size=(n, 1)) if groups else None,
        (tuple("abcdef"[:groups]),) if groups else (),
    )


def rules(limits, directions=("increase", "decrease"), group_limits=None, **statistics):
    return ReleasePolicy(
        name="p",
        metrics=tuple(
            Metric(
                name=f"m{j}",
                role="guardrail" if j else "primary",
                direction=direction,
                min_improvement=limit,
                segment_min_improvement=group_limits[j] if group_limits else None,
            )
            for j, (limit, direction) in enumerate(zip(limits, directions, strict=True))
        ),
        segments=Segments(columns=("g",) if group_limits else (), min_decisions=100),
        statistics=Statistics(**{"candidate_budget": 1, "buckets": 60, **statistics}),
        evidence=EASY,
    )


def judge(data, policy):
    return evaluate(ArraySource(data, clustered=True), policy)


def near(data, slack, directions=("increase", "decrease")):
    """Limits near the estimates, where every verdict can happen."""
    found = estimate(ArraySource(data), rules((0, 0), directions)).metrics
    return tuple(m.dr.estimate + s * m.dr.se for m, s in zip(found, slack, strict=True))


@given(SEEDS, KINDS, DIRECTIONS, SLACK, SLACK)
def test_row_order_changes_nothing(seed, kind, direction, a, b):
    data = make_log(seed, (kind, "yes/no"))
    policy = rules(near(data, (a, b), (direction, "decrease")), (direction, "decrease"))
    mixed = np.random.default_rng(seed + 1).permutation(len(data.action))
    fields = ("features", "action", "propensity", "outcomes", "candidate", "unit")
    other = replace(data, **{f: getattr(data, f)[mixed] for f in fields})

    first, second = judge(data, policy), judge(other, policy)

    assert first.verdict == second.verdict
    for x, y in zip(first.estimates.metrics, second.estimates.metrics, strict=True):
        assert (x.dr.low, x.dr.estimate, x.dr.high) == pytest.approx(
            (y.dr.low, y.dr.estimate, y.dr.high), rel=1e-6, abs=1e-9
        )


@given(SEEDS, KINDS, DIRECTIONS, SLACK, SLACK, st.floats(0, 3), st.floats(0, 3))
def test_a_stricter_limit_never_leads_to_an_approval(seed, kind, direction, a, b, more, again):
    data = make_log(seed, (kind, "yes/no"))
    ways = (direction, "decrease")
    loose = judge(data, rules(near(data, (a, b), ways), ways))
    strict = judge(data, rules(near(data, (a + more, b + again), ways), ways))
    if loose.verdict is not Verdict.APPROVE:
        assert strict.verdict is not Verdict.APPROVE


@given(SEEDS, SLACK, SLACK, st.floats(0, 3))
def test_a_stricter_group_limit_never_leads_to_an_approval(seed, a, b, more):
    data = make_log(seed, groups=3)
    limits = near(data, (a, b))
    loose = judge(data, rules(limits, group_limits=near(data, (-3, -3))))
    strict = judge(data, rules(limits, group_limits=near(data, (-3 + more, -3 + more))))
    if loose.verdict is not Verdict.APPROVE:
        assert strict.verdict is not Verdict.APPROVE


@given(SEEDS, SLACK, SLACK, st.floats(0.05, 1), st.integers(1, 20))
def test_less_allowed_error_never_leads_to_an_approval(seed, a, b, part, budget):
    data = make_log(seed)
    limits = near(data, (a, b))
    loose, strict = rules(limits), rules(limits, alpha=0.05 * part, candidate_budget=budget)
    if judge(data, loose).verdict is not Verdict.APPROVE:
        assert judge(data, strict).verdict is not Verdict.APPROVE


@given(SEEDS, SLACK, SLACK)
def test_one_more_requirement_never_leads_to_an_approval(seed, a, b):
    data = make_log(seed)
    limits = near(data, (a, b))
    alone = judge(replace(data, outcomes=data.outcomes[:, :1]), rules(limits[:1], ("increase",)))
    if alone.verdict is not Verdict.APPROVE:
        assert judge(data, rules(limits)).verdict is not Verdict.APPROVE


@given(SEEDS, KINDS, SLACK, SLACK, st.sampled_from([0.01, 100.0, 1e6]))
@example(seed=161, kind="yes/no", a=-2.0, b=-2.0, scale=0.01)
def test_units_and_the_name_of_the_good_side_do_not_matter(seed, kind, a, b, scale):
    """Cents instead of euros, or `kept` with "increase" instead of `lost` with "decrease"."""
    data = make_log(seed, (kind, "yes/no"))
    limits = near(data, (a, b))
    here = judge(data, rules(limits))
    cents = replace(data, outcomes=data.outcomes * scale)
    assert judge(cents, rules([x * scale for x in limits])).verdict == here.verdict
    flipped = replace(data, outcomes=-data.outcomes)
    assert judge(flipped, rules(limits, ("decrease", "increase"))).verdict == here.verdict


@given(SEEDS, KINDS, DIRECTIONS)
def test_the_range_that_decides_is_never_shorter_than_the_usual_one(seed, kind, direction):
    data = make_log(seed, (kind, "yes/no"))
    found = estimate(ArraySource(data), rules((0, 0), (direction, "decrease"))).metrics
    for metric in (m.dr for m in found):
        usual = 1.6 * metric.se  # a little less than any critical value for alpha = 0.05
        assert metric.low <= metric.estimate - usual
        assert metric.high >= metric.estimate + usual


@given(SEEDS, KINDS)
def test_a_copy_of_the_live_system_is_never_an_improvement(seed, kind):
    rng = np.random.default_rng(seed)
    data = make_log(seed, (kind, "yes/no"))
    n, k = data.candidate.shape
    live = 0.05 + rng.dirichlet(np.ones(k), n)
    live /= live.sum(axis=1, keepdims=True)
    same = replace(data, candidate=live, propensity=live[np.arange(n), data.action])
    report = judge(same, rules((0.0, 0.0)))
    assert report.verdict is not Verdict.APPROVE
    snips = report.estimates.metrics[0].snips
    assert (snips.estimate, snips.se) == pytest.approx((0, 0), abs=1e-9)


@given(SEEDS, KINDS, DIRECTIONS)
@example(4, "yes/no", "increase")
def test_compare_does_not_depend_on_which_candidate_comes_first(seed, kind, direction):
    data = make_log(seed, (kind,))
    other = replace(data, candidate=np.roll(data.candidate, 1, axis=1))
    policy = rules((-1e6,), (direction,))
    a, b = ("a", judge(data, policy)), ("b", judge(other, policy))
    ab, ba = compare([a, b]).pairs[0], compare([b, a]).pairs[0]
    assert ab.better == ba.better
    assert (ab.difference.low, ab.difference.high) == pytest.approx(
        (-ba.difference.high, -ba.difference.low)
    )
    assert compare([a, ("c", a[1])]).pairs[0].better is None


def lists(seed, kind):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(400, 1500))
    logged = rng.uniform(0.1, 0.9, 3)
    shown = rng.random((n, 3)) < logged
    wanted = rng.uniform(0.05, 0.95, 3)
    weight = np.where(shown, wanted / logged, (1 - wanted) / (1 - logged))
    y = np.stack([outcomes(rng, kind, n) for _ in range(3)], axis=1)
    return weight, y[:, :, None], hash_ints(rng.integers(n // 2, size=n))


@given(SEEDS, KINDS, DIRECTIONS, st.floats(-1, 1), st.floats(0, 1))
def test_lists_keep_the_same_rules(seed, kind, direction, limit, more):
    weight, y, unit = lists(seed, kind)
    limit *= float(y.std()) * 0.3
    mixed = np.random.default_rng(seed + 1).permutation(len(unit))

    def verdict(rows, wanted):
        batch = SlateBatch(weight[rows], y[rows], np.ones(weight.shape, bool), unit[rows])
        return judge_slates([batch], rules((wanted,), (direction,)))["verdict"]

    here = verdict(np.arange(len(unit)), limit)
    assert verdict(mixed, limit) == here
    if here != "approve":
        assert verdict(mixed, limit + more * float(y.std())) != "approve"


@given(SEEDS, KINDS, DIRECTIONS, st.floats(0.5, 9.5), st.floats(-1, 1), st.floats(0, 1))
def test_numbers_keep_the_same_rules(seed, kind, direction, price, limit, more):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(600, 1500))
    action, unit = rng.uniform(0, 10, n), hash_ints(rng.integers(n // 2, size=n))
    y = outcomes(rng, kind, n)[:, None]
    limit *= float(y.std()) * 0.3
    mixed = rng.permutation(n)

    def verdict(rows, wanted):
        batch = NumberBatch(action[rows], np.full(n, 0.1), np.full(n, price), y[rows], unit[rows])
        found = judge_numbers(
            [batch],
            rules((wanted,), (direction,)),
            bandwidth=bandwidth_for(float(action.std()), n),
            low=0.0,
            high=10.0,
        )
        return found["verdict"]

    here = verdict(np.arange(n), limit)
    assert verdict(mixed, limit) == here
    if here != "approve":
        assert verdict(mixed, limit + more * float(y.std())) != "approve"
