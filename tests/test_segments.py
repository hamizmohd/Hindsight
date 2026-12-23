"""Group effects, checked against a direct calculation and by repeated simulation."""

from dataclasses import replace

import numpy as np
import pytest
from scipy import stats

from hindsight import segments
from hindsight.config import Metric, ReleasePolicy, Segments, Statistics
from hindsight.data import ArraySource
from hindsight.engine import _RewardModel, estimate
from hindsight.errors import ContractError
from hindsight.gate import Verdict, evaluate
from hindsight.simulate import simulate, true_uplift

NAMES = ("a", "b", "c", "d")


def policy_with(limit=-0.02, minimum=500, columns=("g",), guard_limit=None, **stats_kw):
    return ReleasePolicy(
        name="groups",
        metrics=(
            Metric(
                name="converted",
                role="primary",
                min_improvement=0.0,
                segment_min_improvement=limit,
            ),
            Metric(
                name="complained",
                role="guardrail",
                direction="decrease",
                min_improvement=-0.02,
                segment_min_improvement=guard_limit,
            ),
        ),
        segments=Segments(columns=columns, min_decisions=minimum),
        statistics=Statistics(**{"candidate_budget": 1, **stats_kw}),
    )


def grouped(sim, codes, names=None):
    codes = np.asarray(codes, np.int64).reshape(len(sim.data.action), -1)
    names = names or tuple(NAMES for _ in range(codes.shape[1]))
    return replace(sim, data=replace(sim.data, segments=codes, segment_values=names))


def random_groups(n, sizes, seed):
    p = np.asarray(sizes) / np.sum(sizes)
    return np.random.default_rng(seed).choice(len(p), n, p=p)


def by_value(groups):
    return {(g.column, g.value): g for g in groups}


def test_group_estimates_match_a_direct_calculation():
    n = 6000
    sim = grouped(
        simulate(n, 1, candidate_sharpness=2.0, decisions_per_unit=3),
        random_groups(n, [6, 3, 1], 0),
    )
    d, policy = sim.data, policy_with(guard_limit=-0.05)
    model = _RewardModel(5, 6, 4, 2, 50.0)
    bucket = (d.unit % np.uint64(200)).astype(np.int64)
    model.update(d, bucket % 5)
    model.fit()
    q = model.predict(d, bucket % 5)
    rows = np.arange(n)
    w = d.candidate[rows, d.action] / d.propensity
    dr = np.einsum("nk,nkm->nm", d.candidate, q) + w[:, None] * (d.outcomes - q[rows, d.action])
    result = by_value(estimate(ArraySource(d, batch_rows=n), policy).segments)
    critical_alpha = 0.05 / 6  # three groups, two limited metrics

    for code in range(3):
        inside = d.segments[:, 0] == code
        group = result[("g", NAMES[code])]
        assert group.decisions == inside.sum()
        assert group.effective_sample == pytest.approx(
            w[inside].sum() ** 2 / (w[inside] ** 2).sum()
        )
        used = np.unique(bucket[inside])
        for m, sign in enumerate((1.0, -1.0)):
            gain = sign * (dr[:, m] - d.outcomes[:, m])
            reps = np.array([gain[inside & (bucket != b)].mean() for b in used])
            se = np.sqrt((len(used) - 1) / len(used) * ((reps - reps.mean()) ** 2).sum())
            half = stats.t.ppf(1 - critical_alpha, len(used) - 1) * se
            got = group.metrics[m]
            assert got.estimate == pytest.approx(gain[inside].mean())
            assert got.low == pytest.approx(gain[inside].mean() - half)
            assert got.high == pytest.approx(gain[inside].mean() + half)


def test_one_group_holding_everything_equals_the_overall_effect():
    sim = grouped(simulate(8000, 2, candidate_sharpness=2.0), np.zeros(8000))
    est = estimate(ArraySource(sim.data, batch_rows=997), policy_with())
    (group,) = est.segments
    overall = est.metrics[0].dr
    assert group.metrics[0].estimate == pytest.approx(overall.estimate)
    assert group.metrics[0].low == pytest.approx(overall.low)
    assert group.metrics[1].outcome == "not_judged"  # no limit on this metric
    assert group.metrics[1].limit is None


def test_false_block_rate_across_many_groups_stays_near_alpha():
    """Every group's true effect sits exactly on its limit, the worst case for a false block.

    Groups are drawn independently of the contexts, so each has the population's true effect.
    """
    n, trials, alpha = 8000, 200, 0.2
    truth = true_uplift(candidate_sharpness=2.0)[0]
    policy = policy_with(limit=truth, columns=("g", "h"), alpha=alpha, folds=2, buckets=100)
    blocked = uncorrected = skipped = 0
    for trial in range(trials):
        codes = np.column_stack(
            [random_groups(n, [1] * 4, 2 * trial), random_groups(n, [1] * 4, 2 * trial + 1)]
        )
        sim = grouped(simulate(n, 100 + trial, candidate_sharpness=2.0), codes)
        judged = [g.metrics[0] for g in estimate(ArraySource(sim.data), policy).segments]
        skipped += sum(m.outcome == "not_judged" for m in judged)
        blocked += any(m.outcome == "fail" for m in judged)
        # The same intervals without sharing alpha, to show the correction is what holds the line.
        shrink = stats.norm.ppf(1 - alpha) / stats.norm.ppf(1 - alpha / len(judged))
        uncorrected += any(m.estimate + (m.high - m.estimate) * shrink < truth for m in judged)
    assert 0.05 < blocked / trials < alpha + 0.07  # three Monte Carlo standard errors
    assert uncorrected / trials > 0.5
    assert skipped <= 3  # of 1,600: the balance check rarely misfires on healthy groups


def harmed_world(n=30_000, share=0.12):
    good = simulate(n, 21, candidate_sharpness=2.5)
    bad = simulate(n, 21, candidate_sharpness=-1.0)
    codes = random_groups(n, [1 - share, share], 5)
    candidate = np.where(codes[:, None] == 1, bad.data.candidate, good.data.candidate)
    return grouped(replace(good, data=replace(good.data, candidate=candidate)), codes)


def test_hidden_harm_blocks_and_names_the_group():
    sim = harmed_world()
    plain = policy_with(limit=None, columns=())
    assert evaluate(ArraySource(sim.data), plain).verdict is Verdict.APPROVE
    report = evaluate(ArraySource(sim.data), policy_with())
    assert report.verdict is Verdict.BLOCK
    assert "g=b (converted)" in report.summary and "g=a" not in report.summary
    assert report.metric_outcomes == ("pass", "pass")
    out = report.to_dict()["segments"]
    assert [m["outcome"] for m in out[1]["metrics"]] == ["fail", "not_judged"]


def test_segments_never_change_the_overall_numbers():
    sim = harmed_world(8000)
    a = estimate(ArraySource(sim.data), policy_with())
    b = estimate(ArraySource(sim.data), policy_with(limit=None, columns=()))
    assert a.metrics == b.metrics and a.sensitivity == b.sensitivity
    assert a.diagnostics == b.diagnostics
    assert b.segments == ()


def test_uncertain_groups_never_block_but_are_counted():
    n = 12_000
    sim = grouped(simulate(n, 3, candidate_sharpness=2.0), random_groups(n, [1, 1], 1))
    truth = true_uplift(candidate_sharpness=2.0)[0]
    report = evaluate(ArraySource(sim.data), policy_with(limit=truth))
    assert report.verdict is Verdict.APPROVE
    assert "2 of 2 judged groups are unproven" in report.summary


def test_small_groups_are_reported_but_never_judged():
    sim = harmed_world(share=0.02)  # about 600 of 30,000
    report = evaluate(ArraySource(sim.data), policy_with(minimum=2000))
    small = report.estimates.segments[1]
    assert small.metrics[0].outcome == "not_judged"
    assert small.metrics[0].high < -0.02  # visibly bad, but below the size the policy asks for
    assert report.verdict is Verdict.APPROVE
    assert "1 of 2 groups lack the evidence" in report.summary


def test_a_group_in_too_few_buckets_is_not_judged():
    sim = simulate(20_000, 4, candidate_sharpness=2.0, decisions_per_unit=100)
    codes = np.where(sim.units < 20, 1, 0)  # 2,000 decisions from only 20 users
    codes[sim.units == 199] = 2  # 100 decisions from one user: no interval at all
    est = estimate(ArraySource(grouped(sim, codes).data), policy_with(minimum=100))
    assert [g.metrics[0].outcome == "not_judged" for g in est.segments] == [False, True, True]
    lonely = est.segments[2].metrics[0]
    assert lonely.low is None and lonely.high is None and np.isfinite(lonely.estimate)


def test_a_group_the_old_system_never_explored_is_not_judged():
    sim = simulate(20_000, 5, candidate_sharpness=2.0)
    codes = random_groups(20_000, [9, 1], 2)
    forced = codes == 1
    action = np.where(forced, 0, sim.data.action)
    candidate = sim.data.candidate.copy()
    candidate[forced] = np.tile([0.5, 0.5, 0, 0, 0, 0], (int(forced.sum()), 1))
    data = replace(sim.data, action=action, candidate=candidate)
    data = replace(data, propensity=np.where(forced, 1.0, data.propensity))
    est = estimate(ArraySource(grouped(replace(sim, data=data), codes).data), policy_with())
    assert est.segments[1].metrics[0].outcome == "not_judged"


def test_a_group_without_enough_events_is_not_judged():
    sim = simulate(20_000, 6, candidate_sharpness=2.0)
    codes = random_groups(20_000, [9, 1], 3)
    y = sim.data.outcomes.copy()
    y[codes == 1, 0] = 0
    data = replace(sim.data, outcomes=y)
    est = estimate(ArraySource(grouped(replace(sim, data=data), codes).data), policy_with())
    assert [g.metrics[0].outcome != "not_judged" for g in est.segments] == [True, False]


def test_rare_values_are_pooled_into_other():
    n = 20_000
    codes = random_groups(n, [100] * 45 + [1] * 25, 4)
    names = (tuple(f"v{i:02d}" for i in range(70)),)
    sim = grouped(simulate(n, 7, candidate_sharpness=2.0), codes, names)
    groups = estimate(ArraySource(sim.data, batch_rows=1000), policy_with()).segments
    assert len(groups) == segments.MAX_VALUES + 1
    assert groups[-1].value == segments.OTHER
    assert sum(g.decisions for g in groups) == n
    counts = [g.decisions for g in groups[:-1]]
    assert counts == sorted(counts, reverse=True)


def test_source_without_groups_is_an_error_not_a_silent_pass():
    sim = simulate(2000, 8, candidate_sharpness=2.0)
    with pytest.raises(ContractError, match="no matching groups"):
        estimate(ArraySource(sim.data), policy_with())


def test_too_many_groups_for_memory_is_refused(monkeypatch):
    monkeypatch.setattr(segments, "MAX_CELLS", 100)
    sim = grouped(simulate(2000, 8, candidate_sharpness=2.0), np.zeros(2000))
    with pytest.raises(ContractError, match="Too many groups"):
        estimate(ArraySource(sim.data), policy_with())


def test_a_log_that_changes_between_passes_is_refused():
    sim = grouped(simulate(2000, 8, candidate_sharpness=2.0), np.zeros(2000))

    class Changing:
        actions, clustered, passes = ArraySource(sim.data).actions, False, 0

        def batches(self):
            self.passes += 1
            codes = np.full((2000, 1), self.passes - 1)
            yield replace(sim.data, segments=codes)

    with pytest.raises(ContractError, match="changed"):
        estimate(Changing(), policy_with())
