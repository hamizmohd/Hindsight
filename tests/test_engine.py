from dataclasses import replace

import numpy as np
import pytest

from hindsight.config import Evidence
from hindsight.data import ArraySource, Batch, hash_ints
from hindsight.engine import estimate
from hindsight.gate import Verdict, evaluate
from hindsight.simulate import simulate, true_uplift, with_candidate


def run(sim, policy, **kw):
    return evaluate(ArraySource(sim.data, clustered=True), policy, **kw)


def failed(report):
    return {c.name for c in report.checks if not c.passed}


def test_ips_and_snips_match_a_direct_calculation(make_policy):
    sim = simulate(5000, 1, candidate_sharpness=2.0)
    d = sim.data
    m = estimate(ArraySource(d), make_policy()).metrics[0]
    w = d.candidate[np.arange(5000), d.action] / d.propensity
    y = d.outcomes[:, 0]
    assert m.ips.estimate == pytest.approx((w * y).mean() - y.mean())
    assert m.snips.estimate == pytest.approx((w * y).sum() / w.sum() - y.mean())
    assert m.logged_mean == pytest.approx(y.mean())


def test_ips_standard_error_matches_the_textbook_formula(make_policy):
    sim = simulate(20_000, 2, candidate_sharpness=2.0)
    d = sim.data
    m = estimate(ArraySource(d), make_policy()).metrics[0]
    w = d.candidate[np.arange(20_000), d.action] / d.propensity
    y = d.outcomes[:, 0]
    assert m.ips.se == pytest.approx((w * y - y).std() / np.sqrt(20_000), rel=0.2)


def test_batch_size_does_not_change_the_answer(make_policy):
    sim = simulate(6000, 3, candidate_sharpness=2.0)
    whole = estimate(ArraySource(sim.data, batch_rows=6000), make_policy()).metrics[0]
    pieces = estimate(ArraySource(sim.data, batch_rows=997), make_policy()).metrics[0]
    assert pieces.ips.estimate == pytest.approx(whole.ips.estimate, rel=1e-9)
    # feature scaling comes from the first batch, so the ridge penalty differs very slightly
    assert pieces.dr.estimate == pytest.approx(whole.dr.estimate, abs=whole.dr.se * 0.05)


def test_guardrail_direction_makes_positive_mean_better(make_policy):
    sim = simulate(20_000, 4, candidate_sharpness=2.0)
    m = estimate(ArraySource(sim.data), make_policy()).metrics[1]
    assert m.dr.estimate == pytest.approx(m.logged_mean - m.candidate_mean)
    assert m.dr.low < m.dr.estimate < m.dr.high


def test_no_row_is_scored_by_a_model_that_saw_its_fold(make_policy):
    """Pure noise with one-hot-like features: leakage would show up as a biased direct model."""
    from hindsight.engine import _RewardModel

    sim = simulate(2000, 5, candidate_sharpness=1.0)
    source = ArraySource(sim.data)
    model = _RewardModel(5, 6, 4, 2, 50.0)
    for b in source.batches():
        model.update(b, (b.unit % 5).astype(int))
    model.fit()
    folds = (sim.data.unit % 5).astype(int)
    before = model.predict(sim.data, folds)
    fold0 = folds == 0
    changed = sim.data.outcomes.copy()
    changed[fold0] += 1000
    other = _RewardModel(5, 6, 4, 2, 50.0)
    other.update(replace(sim.data, outcomes=changed), folds)
    other.fit()
    after = other.predict(sim.data, folds)
    assert np.allclose(before[fold0], after[fold0])
    assert not np.allclose(before[~fold0], after[~fold0])


def test_approves_a_better_model_and_blocks_a_worse_one(make_policy):
    good = run(simulate(30_000, 6, candidate_sharpness=3.0), make_policy())
    bad = run(simulate(30_000, 6, candidate_sharpness=-2.0), make_policy())
    assert good.verdict is Verdict.APPROVE
    assert bad.verdict is Verdict.BLOCK


def test_guardrail_harm_blocks_even_when_primary_wins(make_policy):
    sim = simulate(30_000, 7, candidate_sharpness=3.0)
    y = sim.data.outcomes.copy()
    y[:, 1] = y[:, 0]  # everything that converts also complains
    sim = replace(sim, data=replace(sim.data, outcomes=y))
    report = run(sim, make_policy(guardrail=-0.001))
    assert report.metric_outcomes == ("pass", "fail")
    assert report.verdict is Verdict.BLOCK


def test_uncertain_result_says_how_much_data_is_needed(make_policy):
    truth = true_uplift(candidate_sharpness=2.0)[0]
    report = run(simulate(6000, 11, candidate_sharpness=2.0), make_policy(threshold=truth))
    assert report.verdict is Verdict.INSUFFICIENT
    assert not failed(report)
    assert report.decisions_needed is None or report.decisions_needed > 6000


def test_refuses_wrong_propensities(make_policy):
    sim = simulate(30_000, 8, candidate_sharpness=3.0, propensity_error=1.0)
    report = run(sim, make_policy())
    assert report.verdict is Verdict.INSUFFICIENT
    assert failed(report)


def test_names_the_action_whose_propensity_is_wrong(make_policy):
    sim = simulate(30_000, 8, candidate_sharpness=2.0)
    p = np.where(sim.data.action == 2, sim.data.propensity * 0.7, sim.data.propensity)
    report = run(replace(sim, data=replace(sim.data, propensity=p)), make_policy())
    wrong = dict(report.estimates.diagnostics.miscalibrated_actions)
    assert wrong.keys() == {"2"}
    assert wrong["2"] == pytest.approx(1 / 0.7, rel=0.05)


def test_refuses_an_action_that_was_never_logged(make_policy):
    sim = simulate(20_000, 9, candidate_sharpness=2.0)
    new = np.hstack([sim.data.candidate * 0.9, np.full((20_000, 1), 0.1)])
    report = run(with_candidate(sim, new), make_policy())
    assert {"Candidate actions were tried", "Weights balance"} <= failed(report)
    assert report.estimates.diagnostics.unsupported_mass == pytest.approx(0.1)


def test_refuses_when_policies_barely_overlap(make_policy):
    sim = simulate(
        20_000, 10, candidate_sharpness=12.0, logging_sharpness=-12.0, logging_explore=0.005
    )
    assert run(sim, make_policy()).verdict is Verdict.INSUFFICIENT


def test_refuses_once_the_candidate_budget_is_spent(make_policy):
    sim = simulate(30_000, 6, candidate_sharpness=3.0)
    policy = make_policy(budget=2)
    assert run(sim, policy, previous_candidates=1).verdict is Verdict.APPROVE
    assert failed(run(sim, policy, previous_candidates=2)) == {"Candidate budget"}


def test_clustering_widens_intervals_for_repeated_users(make_policy):
    sim = simulate(20_000, 12, candidate_sharpness=2.0)
    index = np.arange(20_000)
    twenty = {
        k: np.repeat(getattr(sim.data, k)[:1000], 20, axis=0)
        for k in ("features", "action", "propensity", "outcomes", "candidate")
    }
    right = replace(sim.data, **twenty, unit=hash_ints(index // 20))
    naive = replace(right, unit=hash_ints(index))
    a = estimate(ArraySource(right), make_policy()).metrics[0].ips.se
    b = estimate(ArraySource(naive), make_policy()).metrics[0].ips.se
    assert a / b == pytest.approx(np.sqrt(20), rel=0.35)


def test_constant_and_huge_features_are_numerically_safe(make_policy):
    sim = simulate(20_000, 13, candidate_sharpness=3.0)
    x = sim.data.features.copy()
    x[:, 0], x[:, 1] = 5.0, x[:, 1] * 1e9 + 1e12
    report = run(replace(sim, data=replace(sim.data, features=x)), make_policy())
    assert report.verdict is Verdict.APPROVE


def test_refuses_harm_hidden_in_a_segment_the_old_system_never_explored(make_policy):
    """Found in review: 1.8% of users always got action 0; the candidate crashes all of them."""
    rng = np.random.default_rng(0)
    n = 40_000
    hidden = rng.random(n) < 0.018
    action = np.where(hidden, 0, rng.integers(0, 2, n))
    y = np.column_stack([rng.random(n) < 0.2 + 0.1 * action, rng.random(n) < 0.002]).astype(float)
    everyone_gets_1 = np.tile([0.0, 1.0], (n, 1))
    for certainty in (1.0, 0.98):  # 0.98: the log hides that no alternative was possible
        batch = Batch(
            hidden[:, None].astype(float),
            action,
            np.where(hidden, certainty, 0.5),
            y,
            everyone_gets_1,
            hash_ints(np.arange(n)),
        )
        report = evaluate(ArraySource(batch), make_policy(guardrail=-0.01))
        assert report.metric_outcomes == ("pass", "pass")
        assert report.verdict is Verdict.INSUFFICIENT
        assert "Weights balance" in failed(report)
        assert ("Candidate actions were tried" in failed(report)) == (certainty == 1.0)


def test_refuses_a_guardrail_that_never_fires(make_policy):
    sim = simulate(30_000, 6, candidate_sharpness=3.0)
    y = sim.data.outcomes.copy()
    y[:, 1] = 0
    y[:5, 1] = 1
    report = run(replace(sim, data=replace(sim.data, outcomes=y)), make_policy())
    assert failed(report) == {"Every metric was observed"}


def test_counts_real_units_not_buckets(make_policy):
    sim = simulate(30_000, 6, candidate_sharpness=3.0, decisions_per_unit=200)
    assert run(sim, make_policy()).estimates.diagnostics.independent_units == 150
    strict = make_policy(evidence=Evidence(min_clusters=5000))
    report = run(sim, strict)
    assert "Enough independent units" in failed(report)
    assert any("estimated 150 independent units" in c.detail for c in report.checks)


def test_refuses_when_the_rules_changed_after_a_result(make_policy):
    sim = simulate(30_000, 6, candidate_sharpness=3.0)
    assert failed(run(sim, make_policy(), same_rules=False)) == {"Rules unchanged"}
