import json
import math

import numpy as np
import pytest

from hindsight import rollout as ro
from hindsight.errors import ContractError
from hindsight.rollout import (
    Action,
    ArmTotals,
    LiveMetric,
    RolloutPlan,
    StageTotals,
    decide,
)

PLAN = RolloutPlan()
CONV = (LiveMetric("converted", 1.0, 0.0),)


def arm(n, *events):
    """Arm totals for 0/1 metrics, where the sum of squares equals the sum."""
    sums = tuple(float(e) for e in events)
    return ArmTotals(n, sums, sums)


def stages(*rows):
    """Build cumulative history from per-stage (n_c, events_c, n_t, events_t)."""
    total = np.zeros(4, dtype=np.int64)
    out = []
    for share, row in zip(PLAN.stages, rows, strict=False):
        total += row
        n_c, e_c, n_t, e_t = (int(v) for v in total)
        out.append(StageTotals(share, arm(n_c, e_c), arm(n_t, e_t)))
    return out


FULL = [
    (1000, 50, 99000, 4950),
    (5000, 250, 95000, 4750),
    (25000, 1250, 75000, 3750),
    (50000, 2500, 50000, 2500),
]


def with_candidate_rate(rate):
    return [(nc, round(nc * rate), nt, et) for nc, _, nt, et in FULL]


# --- actions -----------------------------------------------------------------------------------


def test_too_few_units_holds():
    d = decide(PLAN, CONV, stages((10, 1, 990, 50)))
    assert d.action is Action.HOLD
    assert "500 units" in d.reason
    assert d.stage == 0


def test_no_units_at_all_holds_with_no_numbers():
    d = decide(PLAN, CONV, stages((0, 0, 0, 0)))
    assert d.action is Action.HOLD
    assert d.metrics[0].estimate is None
    assert d.metrics[0].low is None and d.metrics[0].high is None


def test_no_events_yet_is_uncertain_but_advances():
    d = decide(PLAN, CONV, stages((600, 0, 60000, 0)))
    assert d.metrics[0].outcome == "uncertain"
    assert d.metrics[0].high is None
    assert d.action is Action.ADVANCE


def test_no_events_at_final_stage_never_completes():
    rows = [(nc, 0, nt, 0) for nc, _, nt, _ in FULL]
    assert decide(PLAN, CONV, stages(*rows)).action is Action.HOLD


def test_enough_units_advances():
    d = decide(PLAN, CONV, stages((600, 30, 59400, 2970)))
    assert d.action is Action.ADVANCE
    assert "5%" in d.reason


def test_harm_rolls_back_and_wins_over_too_few_units():
    d = decide(PLAN, CONV, stages((400, 40, 39600, 7920)))
    assert d.action is Action.ROLLBACK
    assert d.metrics[0].outcome == "fail"
    assert d.metrics[0].high < 0


def test_final_stage_completes_only_when_proven():
    assert decide(PLAN, CONV, stages(*with_candidate_rate(0.065))).action is Action.COMPLETE
    flat = decide(PLAN, CONV, stages(*with_candidate_rate(0.05)))
    assert flat.action is Action.HOLD
    assert "converted" in flat.reason


def test_complete_needs_every_metric():
    metrics = (*CONV, LiveMetric("errors", -1.0, 0.0))
    history = []
    total = np.zeros(6, dtype=np.int64)
    for share, (nc, _, nt, et) in zip(PLAN.stages, FULL, strict=True):
        total += (nc, round(nc * 0.065), round(nc * 0.05), nt, et, et)
        n_c, a, b, n_t, c, e = (int(v) for v in total)
        history.append(StageTotals(share, arm(n_c, a, b), arm(n_t, c, e)))
    d = decide(PLAN, metrics, history)
    assert [m.outcome for m in d.metrics] == ["pass", "uncertain"]
    assert d.action is Action.HOLD


def test_sign_makes_lower_better():
    errors = (LiveMetric("errors", -1.0, 0.0),)
    d = decide(PLAN, errors, stages(*with_candidate_rate(0.08)))
    assert d.action is Action.ROLLBACK
    assert d.metrics[0].estimate == pytest.approx(-0.03, abs=1e-3)


def test_negative_limit_allows_small_loss():
    metrics = (LiveMetric("converted", 1.0, -0.02),)
    assert decide(PLAN, metrics, stages(*with_candidate_rate(0.049))).action is Action.COMPLETE


def test_first_events_in_a_tiny_arm_do_not_trigger():
    # A 1% arm with no conversions at all has no variance of its own.
    metrics = CONV
    d = decide(PLAN, metrics, stages((120, 0, 11880, 119)))
    assert d.metrics[0].outcome == "uncertain"


def test_constant_but_different_arms_stay_finite():
    d = decide(PLAN, CONV, stages((600, 600, 600, 0)))
    m = d.metrics[0]
    assert m.outcome == "pass" and math.isfinite(m.low)


def test_continuous_metric_with_large_offset():
    rng = np.random.default_rng(1)

    def totals(x):
        return ArmTotals(len(x), (float(x.sum()),), (float((x * x).sum()),))

    c, t = rng.normal(210, 20, 2000), rng.normal(200, 20, 2000)
    latency = (LiveMetric("latency_ms", -1.0, 0.0),)
    d = decide(PLAN, latency, [StageTotals(0.01, totals(c), totals(t))])
    assert d.action is Action.ROLLBACK


# --- pooling -----------------------------------------------------------------------------------


def test_simpsons_paradox_cannot_occur():
    # Candidate is better inside each stage, but most of its traffic falls in the bad period,
    # so naively summed arms would make it look far worse.
    rows = [(1000, 420, 99000, 39600), (20000, 1200, 20000, 800)]
    n_c, e_c, n_t, e_t = np.sum(rows, axis=0)
    assert e_c / n_c < e_t / n_t
    m = decide(PLAN, CONV, stages(*rows)).metrics[0]
    assert m.estimate == pytest.approx(0.02, abs=1e-3)
    assert m.outcome == "pass"


def test_stage_with_an_empty_arm_is_ignored():
    with_it = decide(PLAN, CONV, stages((600, 30, 59400, 2970), (0, 0, 5000, 2500)))
    without = decide(PLAN, CONV, stages((600, 30, 59400, 2970)))
    assert with_it.metrics[0] == without.metrics[0]


def test_bounds_tighten_with_data():
    small = decide(PLAN, CONV, stages((1000, 50, 1000, 50))).metrics[0]
    large = decide(PLAN, CONV, stages((100_000, 5000, 100_000, 5000))).metrics[0]
    assert large.high - large.low < (small.high - small.low) / 5


def test_to_dict_is_strict_json():
    for history in (stages((0, 0, 0, 0)), stages((600, 30, 59400, 2970))):
        payload = decide(PLAN, CONV, history).to_dict()
        assert json.loads(json.dumps(payload, allow_nan=False)) == payload
        assert payload["action"] in {"hold", "advance"}
        assert set(payload["metrics"][0]) == {"name", "estimate", "low", "high", "outcome"}


# --- sample ratio mismatch ----------------------------------------------------------------------


def test_split_mismatch_holds():
    d = decide(PLAN, CONV, stages((2000, 100, 98000, 4900)))
    assert d.action is Action.HOLD
    assert d.split_mismatch
    assert "sample ratio mismatch" in d.reason


def test_harm_still_rolls_back_under_mismatch():
    d = decide(PLAN, CONV, stages((2000, 20, 98000, 4900)))
    assert d.action is Action.ROLLBACK
    assert d.split_mismatch and "router" in d.reason


def test_split_false_alarms_under_peeking_stay_rare():
    rng = np.random.default_rng(3)
    cand = rng.binomial(100, 0.05, size=(4000, 300)).cumsum(axis=1).astype(float)
    total = 100.0 * np.arange(1, 301)
    counts = np.stack([cand, total - cand])[..., None]
    alarmed = (ro._split_log_evidence(counts, np.array([0.05])) >= -math.log(0.05)).any(axis=1)
    assert alarmed.mean() <= 0.05


# --- validation ---------------------------------------------------------------------------------


def one(candidate, control=None):
    return [StageTotals(0.01, candidate, control or arm(10, 1))]


@pytest.mark.parametrize(
    "bad",
    [
        arm(-1, 0),
        ArmTotals(1.5, (1.0,), (1.0,)),
        ArmTotals(True, (1.0,), (1.0,)),
        ArmTotals(10, (math.nan,), (1.0,)),
        ArmTotals(10, (1.0,), (math.inf,)),
        ArmTotals(10, (1e200,), (1e300,)),
        ArmTotals(10, (1.0,), (-1.0,)),
        ArmTotals(10, (10.0,), (5.0,)),
        ArmTotals(0, (1.0,), (1.0,)),
        ArmTotals(0, (0.0,), (1.0,)),
        ArmTotals(10, (), ()),
        ArmTotals(10, (1.0, 2.0), (1.0, 4.0)),
        ArmTotals(10, ("1",), (1.0,)),
        None,
    ],
)
def test_bad_totals_are_refused(bad):
    with pytest.raises(ContractError):
        decide(PLAN, CONV, one(bad))


@pytest.mark.parametrize(
    ("first", "second"),
    [
        (arm(100, 5), arm(90, 5)),  # units disappear
        (arm(100, 5), arm(100, 6)),  # events without units
        (arm(100, 50), arm(200, 40)),  # sums of 0/1 data fall
        (arm(100, 5), arm(101, 25)),  # impossible increment
    ],
)
def test_impossible_increments_are_refused(first, second):
    history = [StageTotals(0.01, first, first), StageTotals(0.05, second, second)]
    with pytest.raises(ContractError):
        decide(PLAN, CONV, history)


def test_history_length_and_shares():
    with pytest.raises(ContractError, match="empty"):
        decide(PLAN, CONV, [])
    with pytest.raises(ContractError, match="only 4"):
        decide(PLAN, CONV, [StageTotals(0.01, arm(1, 0), arm(1, 0))] * 5)
    for share in (0.02, math.nan, "0.01"):
        with pytest.raises(ContractError, match="share"):
            decide(PLAN, CONV, [StageTotals(share, arm(1, 0), arm(1, 0))])


@pytest.mark.parametrize(
    "metrics",
    [
        (),
        (LiveMetric("a", 0.0, 0.0),),
        (LiveMetric("a", 1.0, math.nan),),
        (LiveMetric("a", 1.0, 0.0), LiveMetric("a", 1.0, 0.0)),
    ],
)
def test_bad_metrics_are_refused(metrics):
    with pytest.raises(ContractError):
        decide(PLAN, metrics, stages((10, 1, 10, 1)))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"stages": ()},
        {"stages": [0.1, 0.5]},
        {"stages": (0.0, 0.5)},
        {"stages": (0.5, 1.0)},
        {"stages": (0.5, 0.5)},
        {"stages": (math.nan,)},
        {"min_units_per_stage": 1},
        {"min_units_per_stage": 2.5},
        {"alpha": 0.0},
        {"alpha": 0.5},
        {"alpha": math.nan},
        {"max_split_imbalance_p": 0.0},
        {"max_split_imbalance_p": 1.0},
    ],
)
def test_bad_plans_are_refused(kwargs):
    with pytest.raises(ContractError):
        RolloutPlan(**kwargs)


def test_arm_count_boundary_without_numpy():
    # Bypass the simulation helpers so their integer width cannot mask the production limit.
    for n in (10**15, 10**15 + 1):
        stage = StageTotals(PLAN.stages[0], arm(10**12, 0), arm(n, 0))
        if n == 10**15:
            decide(PLAN, CONV, [stage])
        else:
            with pytest.raises(ContractError, match="count must be"):
                decide(PLAN, CONV, [stage])


def test_unicode_metric_name_and_huge_counts():
    metrics = (LiveMetric("conversión ✓", 1.0, 0.0),)
    d = decide(PLAN, metrics, stages((10**12, 5 * 10**10, 99 * 10**12, 495 * 10**10)))
    assert d.metrics[0].name == "conversión ✓"
    assert math.isfinite(d.metrics[0].high)


# --- error rates under continuous peeking -------------------------------------------------------


def peek(rate_c, rate_t, share, trials, looks, batch, seed):
    """False-alarm style simulation of one stage through the code ``decide`` runs."""
    rng = np.random.default_rng(seed)
    n_c = rng.binomial(batch, share, size=(trials, looks))
    n_t = batch - n_c
    s_c, s_t = rng.binomial(n_c, rate_c), rng.binomial(n_t, rate_t)
    counts = np.stack([n_c, n_t]).cumsum(axis=2).astype(float)[..., None]
    sums = np.stack([s_c, s_t]).cumsum(axis=2).astype(float)[..., None]
    est, low, high, ready = ro._sequence(
        counts, sums, sums, ro._tuning(PLAN), (PLAN.alpha, PLAN.alpha)
    )
    return est, low, high, ready


@pytest.mark.parametrize(("rate", "share"), [(0.05, 0.5), (0.05, 0.05), (0.005, 0.25)])
def test_false_rollback_under_peeking_beats_repeated_t_tests(rate, share):
    est, low, high, ready = peek(rate, rate, share, 2000, 200, 1000, 11)
    ours = (ready & (high < 0)).any(axis=1).mean()
    w = 1000 * share * (1 - share) * np.arange(1, 201)
    se = np.sqrt(rate * (1 - rate) / w)  # the true variance: kinder to the t-test than reality
    naive = (ready & (est + 1.645 * se < 0)).any(axis=1).mean()
    assert ours <= PLAN.alpha
    assert naive > 3 * PLAN.alpha
    assert (ready & (low > 0)).any(axis=1).mean() <= PLAN.alpha


def test_decide_itself_under_peeking_with_adaptive_stages():
    rng = np.random.default_rng(5)
    wrong = 0
    for _ in range(200):
        rows, stage = [[0, 0, 0, 0]], 0
        for _look in range(40):
            n_c = int(rng.binomial(1000, PLAN.stages[stage]))
            added = (n_c, rng.binomial(n_c, 0.1), 1000 - n_c, rng.binomial(1000 - n_c, 0.1))
            rows[-1] = [a + int(b) for a, b in zip(rows[-1], added, strict=True)]
            d = decide(PLAN, CONV, stages(*rows))
            if d.action in (Action.ROLLBACK, Action.COMPLETE):
                wrong += 1
                break
            # Advance only when results look good: the dependence pooling has to survive.
            estimate = d.metrics[0].estimate
            if d.action is Action.ADVANCE and estimate is not None and estimate > 0:
                rows.append([0, 0, 0, 0])
                stage += 1
    # Two kinds of mistake, each with its own budget.
    assert wrong / 200 <= 2 * PLAN.alpha


def repeated(n, once, often, times):
    """An arm in which some users fail once, and others `times` times."""
    return ArmTotals(n, (float(once + often * times),), (float(once + often * times**2),))


def test_a_user_who_fails_every_time_may_not_have_been_seen_yet():
    # With the new model 1 user in 1,000 fails in all of 20 decisions, which is just the limit.
    # After 3,000 users, 5% of the rollouts have not met one. All looks well then, up to 2.9.0.
    failed = (LiveMetric("failed", -1.0, -0.02, 20.0),)
    history = [
        StageTotals(0.01, repeated(500, 2, 0, 20), repeated(49_500, 198, 0, 20)),
        StageTotals(0.05, repeated(1_000, 4, 0, 20), repeated(59_000, 236, 0, 20)),
        StageTotals(0.25, repeated(1_500, 6, 0, 20), repeated(60_500, 242, 0, 20)),
        StageTotals(0.5, repeated(3_000, 12, 0, 20), repeated(62_000, 248, 0, 20)),
    ]
    decision = decide(PLAN, failed, history)
    assert decision.action is Action.HOLD
    assert decision.metrics[0].outcome == "uncertain"
    # Among 30,000 users somebody would have been seen.
    history[-1] = StageTotals(0.5, repeated(30_000, 120, 0, 20), repeated(89_000, 356, 0, 20))
    assert decide(PLAN, failed, history).action is Action.COMPLETE


def test_the_reason_says_why_a_rollout_with_good_results_still_waits():
    """`Keep collecting` alone would leave people guessing, for weeks if a few users are busy."""
    history, new, old = [], 0, 0  # cumulative
    for share in PLAN.stages:
        new += round(60_000 * share)
        old += 60_000 - round(60_000 * share)
        history.append(StageTotals(share, arm(new, new // 100), arm(old, old // 100)))
    calm = (LiveMetric("failed", -1.0, -0.02, 1.0),)
    assert decide(PLAN, calm, history).action is Action.COMPLETE
    busy = decide(PLAN, (LiveMetric("failed", -1.0, -0.02, 200.0),), history)
    assert busy.action is Action.HOLD
    assert "Not met yet: one user can have about 200 results of failed" in busy.reason
    unproven = decide(PLAN, (LiveMetric("failed", -1.0, -0.0001, 200.0),), history)
    assert unproven.action is Action.HOLD and "Not met yet" not in unproven.reason


def test_a_user_who_loses_every_success_may_not_have_been_seen_yet():
    # Nearly all of 20 decisions succeed. With the new model 1 user in 1,000 loses all of them,
    # which is just the limit. At a last step of 5%, 2,700 users of the new model may show none.
    plan = RolloutPlan(stages=(0.01, 0.05))
    solved = (LiveMetric("solved", 1.0, -0.02, 20.0),)

    def users(n, lacking, none=0):
        full = n - lacking - none
        return ArmTotals(n, (20 * full + 19 * lacking,), (400 * full + 361 * lacking,))

    history = [
        StageTotals(0.01, users(500, 2), users(49_500, 198)),
        StageTotals(0.05, users(2_700, 11), users(91_300, 365)),
    ]
    decision = decide(plan, solved, history)
    assert decision.action is Action.HOLD
    assert decision.metrics[0].outcome == "uncertain"
    history[-1] = StageTotals(0.05, users(60_500, 242, 6), users(1_189_500, 4_758))
    assert decide(plan, solved, history).action is Action.COMPLETE


def test_repeated_failures_at_the_limit_rarely_complete():
    failed, wrong = (LiveMetric("failed", -1.0, -0.02, 20.0),), 0
    for seed in range(60):
        rng = np.random.default_rng(seed)
        total, history, stage = np.zeros((2, 3)), [], 0
        for _look in range(100):
            new = int(rng.binomial(1000, PLAN.stages[stage]))
            for i, n in enumerate((new, 1000 - new)):
                often = rng.binomial(n, 0.001) if i == 0 else 0
                once = rng.binomial(n, 0.004)
                total[i] += n, once + 20 * often, once + 400 * often
            arms = [ArmTotals(int(n), (t,), (q,)) for n, t, q in total]
            history = [*history[:stage], StageTotals(PLAN.stages[stage], *arms)]
            action = decide(PLAN, failed, history).action
            if action is Action.COMPLETE:
                wrong += 1
                break
            if action is Action.ADVANCE:
                stage += 1
    assert wrong <= 3  # 5%. It was 11 up to 2.9.0


def test_real_harm_is_caught():
    _, _, high, ready = peek(0.03, 0.05, 0.05, 500, 200, 1000, 13)
    assert (ready & (high < 0)).any(axis=1).mean() > 0.99


def test_signed_metric_centred_on_zero_can_still_roll_back():
    # Sum squared over sum of squares is tiny here, which must not read as "no events".
    def totals(mean, n=5000, sd=1.0):
        return ArmTotals(n, (n * mean,), (n * (mean * mean + sd * sd),))

    margin = (LiveMetric("margin", 1.0, 0.0),)
    d = decide(PLAN, margin, [StageTotals(0.01, totals(-0.1), totals(0.001, 495_000))])
    assert d.action is Action.ROLLBACK


ERRORS = (LiveMetric("errors", -1.0, -0.01, 1.0),)  # at most 1 more error per 100 users


@pytest.mark.parametrize("failures", [25, 50])  # 5% and 10%, against 0.1% today
def test_rare_errors_in_a_small_arm_roll_back(failures):
    d = decide(PLAN, ERRORS, stages((500, failures, 49500, 50)))
    assert d.action is Action.ROLLBACK
    assert d.metrics[0].outcome == "fail"


def test_a_drop_from_a_near_perfect_rate_rolls_back():
    delivered = (LiveMetric("delivered", 1.0, -0.01, 1.0),)
    d = decide(PLAN, delivered, stages((500, 450, 49500, 49450)))
    assert d.action is Action.ROLLBACK


def test_one_rare_error_does_not_roll_back():
    d = decide(PLAN, ERRORS, stages((500, 1, 49500, 50)))
    assert d.action is Action.ADVANCE
    assert d.reason.endswith("Not proven yet: errors.")  # advancing is not an all-clear


def test_advancing_with_everything_proven_names_nothing():
    d = decide(PLAN, CONV, stages((5000, 500, 495_000, 24_750)))
    assert d.action is Action.ADVANCE
    assert "Not proven" not in d.reason


def test_harm_in_fewer_users_than_the_floor_does_not_roll_back():
    d = decide(PLAN, ERRORS, stages((90, 45, 8910, 9)))
    assert d.metrics[0].high < ERRORS[0].min_improvement  # only the floor holds it back
    assert d.metrics[0].outcome != "fail"
    assert d.action is Action.HOLD


def test_few_events_still_cannot_prove_a_gain():
    # Better by this bound, but only 5 events are expected in the smaller arm.
    d = decide(PLAN, CONV, stages((500, 40, 49500, 460)))
    assert d.metrics[0].low > 0
    assert d.metrics[0].outcome == "uncertain"
