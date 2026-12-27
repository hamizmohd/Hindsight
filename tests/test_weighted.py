import numpy as np
import pytest

from hindsight.config import Metric, ReleasePolicy, Segments, Statistics
from hindsight.data import ArraySource, hash_ints
from hindsight.engine import estimate
from hindsight.errors import ContractError
from hindsight.export import report_html, report_markdown
from hindsight.gate import evaluate
from hindsight.simulate import simulate
from hindsight.weighted import Accumulator, judge, require_no_segments


def accumulate(policy, weight, outcomes, unit=None, chunk=None):
    n = len(weight)
    unit = hash_ints(np.arange(n)) if unit is None else unit
    acc = Accumulator(policy)
    for start in range(0, n, chunk or n):
        s = slice(start, start + (chunk or n))
        acc.add(weight[s, None], outcomes[s, None, :], unit[s])
    return acc.finish()


def report_of(result, policy, **kw):
    options = {
        "kind": "test",
        "assumption": "nothing.",
        "clustered": False,
        "previous_candidates": 0,
        "same_rules": True,
    }
    return judge(result, policy, **{**options, **kw})


def test_matches_the_engine_snips_and_ips(make_policy):
    policy = make_policy()
    data = simulate(6000, 1, candidate_sharpness=2.0).data
    engine = estimate(ArraySource(data), policy)
    w = data.candidate[np.arange(6000), data.action] / data.propensity

    mine = accumulate(policy, w, data.outcomes, data.unit, chunk=700).estimates

    for theirs, ours in zip(engine.metrics, mine.metrics, strict=True):
        for name in ("snips", "ips"):
            a, b = getattr(theirs, name), getattr(ours, name)
            assert (a.estimate, a.se, a.low, a.high) == pytest.approx(
                (b.estimate, b.se, b.low, b.high)
            )
        assert (ours.dr.estimate, ours.dr.se) == (ours.snips.estimate, ours.snips.se)
        # The interval that decides allows for luck in its own error, so it is never shorter.
        assert ours.dr.low <= ours.snips.low and ours.dr.high >= ours.snips.high
        assert ours.logged_mean == pytest.approx(theirs.logged_mean)
    d, e = mine.diagnostics, engine.diagnostics
    assert d.events == e.events
    assert d.effective_sample == pytest.approx(e.effective_sample)
    assert d.max_weight_share == pytest.approx(e.max_weight_share)
    assert d.independent_units == e.independent_units


def test_rare_failures_at_the_limit_are_not_passed_too_often():
    # Failures rise from 0.3% to 1.3% where the candidate acts, exactly the limit. The usual
    # interval passed 12% of such logs, where 5% is allowed.
    share, more, n, logs = 0.06, 0.01, 10_000, 300
    limit = -more * (1 - share)
    failed = Metric(name="failed", role="primary", direction="decrease", min_improvement=limit)
    policy = ReleasePolicy(
        name="rare", metrics=(failed,), statistics=Statistics(candidate_budget=1)
    )
    passed = usual = 0
    for seed in range(logs):
        rng = np.random.default_rng(seed)
        taken = rng.random(n) < share
        y = (rng.random(n) < np.where(taken, 0.003 + more, 0.003)).astype(float)
        metric = accumulate(policy, taken / share, y[:, None]).estimates.metrics[0]
        passed += metric.dr.low > limit
        usual += metric.snips.low > limit
    assert passed / logs <= 0.075  # 4.4% in 800 logs; the rest is room for chance
    assert usual / logs > 0.075  # so this world does show the fault


def test_hand_computed_values_and_sign(make_policy):
    policy = make_policy()
    w = np.array([2.0, 0.0, 1.0, 1.0])
    y = np.array([[1, 1], [0, 0], [1, 0], [0, 0]], float)

    good, bad = accumulate(policy, w, y).estimates.metrics

    assert good.snips.estimate == pytest.approx(3 / 4 - 1 / 2)
    assert good.ips.estimate == pytest.approx(3 / 4 - 1 / 2)
    assert bad.snips.estimate == pytest.approx(-(1 / 2 - 1 / 4))  # decrease: positive is better


def test_events_counted_in_one_pass_when_extremes_arrive_late(make_policy):
    y = np.zeros((300, 2))
    y[:100] = 5  # the first batch looks constant
    y[200:210] = -1

    d = accumulate(make_policy(), np.ones(300), y, chunk=100).estimates.diagnostics

    assert d.events == (110, 110)  # rows away from the usual value, which is 0 here


def test_report_has_the_shape_the_rest_of_the_product_reads(make_policy):
    policy = make_policy(threshold=-0.5, guardrail=-0.5)
    data = simulate(3000, 2, candidate_sharpness=1.0).data
    reference = evaluate(ArraySource(data), policy).to_dict()
    w = data.candidate[np.arange(3000), data.action] / data.propensity

    report = report_of(accumulate(policy, w, data.outcomes), policy)

    assert set(report) == set(reference) | {"kind", "assumption"}
    assert set(report["metrics"][0]) == set(reference["metrics"][0])
    assert set(report["diagnostics"]) == set(reference["diagnostics"])
    assert report["verdict"] == "approve"
    assert "assumes: nothing." in report["summary"]
    assert "Propensities match reality" not in [c["name"] for c in report["checks"]]
    item = {"report": report, "id": "x"}
    assert "assumes" in report_html(item) and "assumes" in report_markdown(item)


def test_budget_rules_and_alpha_are_enforced():
    policy = ReleasePolicy(
        name="p",
        metrics=(Metric(name="m", role="primary", min_improvement=-1),),
        statistics=Statistics(candidate_budget=2),
    )
    y = (np.arange(3000) % 3 == 0).astype(float)[:, None]
    result = accumulate(policy, np.ones(3000), y)

    assert result.estimates.confidence == pytest.approx(0.95)
    spent = report_of(result, policy, previous_candidates=2)
    changed = report_of(result, policy, same_rules=False)
    assert spent["verdict"] == changed["verdict"] == "insufficient_evidence"


def test_wrong_weights_are_refused(make_policy):
    y = np.random.default_rng(0).integers(0, 2, (4000, 2)).astype(float)
    result = accumulate(make_policy(), np.full(4000, 1.3), y)

    assert not result.balance.passed
    assert report_of(result, make_policy())["verdict"] == "insufficient_evidence"


def test_one_cluster_and_segments_are_rejected(make_policy):
    acc = Accumulator(make_policy())
    acc.add(np.ones((10, 1)), np.zeros((10, 1, 2)), np.zeros(10, np.uint64))
    with pytest.raises(ContractError, match="one cluster"):
        acc.finish()
    with pytest.raises(ContractError, match="Group limits"):
        require_no_segments(make_policy(segments=Segments(columns=("device",))))
