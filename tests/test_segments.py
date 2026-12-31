"""Group effects, checked against a direct calculation and by repeated simulation."""

import json
import shutil
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from scipy import optimize, stats
from test_kits import needs_node, node

from hindsight import segments
from hindsight.config import Metric, ReleasePolicy, Segments, Statistics
from hindsight.data import ArraySource, Batch, hash_ints
from hindsight.drift import ContextDrift
from hindsight.engine import _RewardModel, estimate
from hindsight.errors import ContractError
from hindsight.gate import Verdict, evaluate
from hindsight.simulate import simulate, true_uplift

NAMES = ("a", "b", "c", "d")
STATIC = Path(__file__).resolve().parents[1] / "src" / "hindsight" / "static"
SEEDS = range(300)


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


def third_over_second(values, weights=None):
    values = values - np.average(values, weights=weights)
    return np.average(values**3, weights=weights) / np.average(values**2, weights=weights)


def bucket_clumps(values, bucket):
    """The variance between buckets over that of independent rows, at least 1."""
    values = values - values.mean()
    sums = np.array([values[bucket == b].sum() for b in np.unique(bucket)])
    return max(1.0, len(sums) / (len(sums) - 1) * (sums**2).sum() / (values**2).sum())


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
            together = max(
                bucket_clumps(sign * (dr[:, m] - d.outcomes[:, m]), bucket),
                bucket_clumps(gain[inside], bucket[inside]),
            )
            # The share of each bucket in the variance, by its decisions and by their square.
            rows_in = np.array([(inside & (bucket == b)).sum() for b in used])
            alone, habits = rows_in / rows_in.sum(), rows_in**2 / (rows_in**2).sum()
            part = alone + (together - 1) * habits
            values = min(len(used) - 1, 1 / (alone**2).sum(), 2 * part.sum() ** 2 / (part**2).sum())
            half = stats.t.ppf(1 - critical_alpha, values) * se
            got = group.metrics[m]
            assert got.estimate == pytest.approx(gain[inside].mean())
            assert got.se == pytest.approx(se)
            # Each end is where the estimate is `critical` standard errors away, if the squared
            # error grows by `slope` for each unit it is further off (see skew.py).
            y, z = sign * d.outcomes[:, m], half / se
            far = (w[inside] - 1) ** 2
            size = ((w[inside] - 1) ** 3).sum() / far.sum()
            # The whole log counts too, because a small group may miss the large values.
            bad = [third_over_second(y), third_over_second(y, (w - 1) ** 2)]
            bad.append(third_over_second(y[inside]))
            bad.append(third_over_second(y[inside], far))
            every = bucket_clumps(d.outcomes[:, m], bucket)
            both = min(every, bucket_clumps(w, bucket))
            clumps = max(both, together)
            step = size * clumps + every - 1
            assert size > 0
            x, u = w[inside] - 1, y[inside] - y[inside].mean()
            worse, better = max(0, -min(bad)), max(0, *bad)
            for end, near, other, way in (
                (got.low, worse, better, -1),
                (got.high, better, worse, 1),
            ):
                # As if results at the largest weight were missed, as many as chance can hide.
                most = x.max() * near
                lost = -np.log(critical_alpha)
                direct = way * ((x * u) ** 3).sum() + lost * most**3
                direct /= ((x * u) ** 2).sum() + lost * most**2
                # Clumps matter in both directions, weights only in theirs.
                slope = max(near * step, other * (every - 1), direct * clumps + near * (every - 1))
                slope /= inside.sum()

                def excess(x, z=z, se=se, slope=slope):
                    return x * x - z * z * (se * se + slope * x)

                distance = optimize.brentq(excess, half / 2, 1)
                assert z > 2  # so nothing is added for whole numbers
                assert abs(end - got.estimate) == pytest.approx(distance)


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


def one_harmed(seed, then=0.6235, minimum=500, n=6_000):
    """The average gains, and one group in ten loses 15 points where 6 are allowed."""
    rng = np.random.default_rng(seed)
    codes, action = (rng.random(n) < 0.1).astype(int), (rng.random(n) < 0.15).astype(int)
    rate = np.where(action == 0, 0.8, np.where(codes == 1, then, 0.85))
    data = Batch(
        np.column_stack([codes, rng.normal(size=n)]).astype(float),
        action,
        np.where(action == 1, 0.15, 0.85),
        (rng.random(n) < rate).astype(float)[:, None],
        np.tile([0.0, 1.0], (n, 1)),
        hash_ints(np.arange(n)),
        codes[:, None],
        (NAMES,),
    )
    policy = ReleasePolicy(
        name="groups",
        metrics=(
            Metric(
                name="solved", role="primary", min_improvement=-0.03, segment_min_improvement=-0.06
            ),
        ),
        segments=Segments(columns=("g",), min_decisions=minimum),
    )
    return evaluate(ArraySource(data), policy)


def test_no_approval_while_a_judged_group_looks_clearly_worse_than_its_limit():
    """Not proven, so it cannot block. Versions up to 2.9.0 approved such logs.

    Clearly is half a standard error. Among many sound groups, some are a little beyond by luck.
    """
    unclear = slightly = 0
    for seed in range(80):  # the second half loses just what is allowed
        report = one_harmed(seed) if seed < 50 else one_harmed(seed, 0.73)
        small = report.estimates.segments[1].metrics[0]
        if report.metric_outcomes == ("pass",) and small.outcome == "uncertain":
            slightly += small.limit - small.se / 2 < small.estimate < small.limit
            if small.estimate < small.limit - small.se / 2:
                unclear += 1
                assert report.verdict is Verdict.INSUFFICIENT
                assert "g=b (solved)" in report.summary and "g=a" not in report.summary
            else:
                assert report.verdict is Verdict.APPROVE
    assert unclear >= 5 and slightly >= 3


def test_a_group_that_is_one_customer_cannot_hide_its_harm():
    """No spread between customers can be measured, so it is not judged. Its 240 decisions fall from
    80% to 5% solved with the new model, while the average gains."""
    passed = 0
    for seed in range(5):
        rng, n = np.random.default_rng(seed), 8_000
        codes, action = (rng.random(n) < 0.03).astype(int), (rng.random(n) < 0.15).astype(int)
        rate = np.where(action == 0, 0.8, np.where(codes == 1, 0.05, 0.87))
        data = Batch(
            np.column_stack([codes, rng.normal(size=n)]).astype(float),
            action,
            np.where(action == 1, 0.15, 0.85),
            (rng.random(n) < rate).astype(float)[:, None],
            np.tile([0.0, 1.0], (n, 1)),
            hash_ints(np.where(codes == 1, n, np.arange(n))),
            codes[:, None],
            (NAMES,),
        )
        policy = ReleasePolicy(
            name="groups",
            metrics=(
                Metric(
                    name="solved", role="primary", min_improvement=0, segment_min_improvement=-0.06
                ),
            ),
            segments=Segments(columns=("g",)),
            statistics=Statistics(candidate_budget=1),
        )
        report = evaluate(ArraySource(data, clustered=True), policy)
        big = report.estimates.segments[1]
        assert big.decisions >= 200 and big.metrics[0].se is None
        assert big.metrics[0].outcome == "not_judged" and big.metrics[0].suspect
        assert "g=b (solved)" in report.summary
        if report.metric_outcomes == ("pass",):
            passed += 1
            assert report.verdict is Verdict.INSUFFICIENT
    assert passed >= 2


def test_a_log_out_of_date_still_names_the_unproven_groups():
    n = 20_000
    sim = grouped(simulate(n, 3, candidate_sharpness=2.0), random_groups(n, [0.98, 0.02], 1))
    old = ContextDrift("major", n, n, (), None, ("Today's traffic differs.",), ())
    fresh, stale = (evaluate(ArraySource(sim.data), policy_with(), recent=r) for r in (None, old))
    assert fresh.verdict is Verdict.APPROVE and "g=b (converted)" in fresh.summary
    assert stale.verdict is Verdict.INSUFFICIENT and "Today's traffic differs." in stale.summary
    assert "g=b (converted)" in stale.summary


def test_every_unproven_group_is_named():
    n = 12_000
    names = tuple(f"v{i}" for i in range(8))
    sim = grouped(simulate(n, 3, candidate_sharpness=2.0), random_groups(n, [1] * 8, 1), (names,))
    truth = true_uplift(candidate_sharpness=2.0)[0]
    report = evaluate(ArraySource(sim.data), policy_with(limit=truth, minimum=100))
    open_ones = [g for g in report.estimates.segments if g.metrics[0].outcome == "uncertain"]
    assert len(open_ones) > 5
    for group in open_ones:
        assert f"g={group.value} (converted)" in report.summary


@needs_node
def test_the_page_names_every_unproven_group_and_says_what_to_do(tmp_path):
    def group(value, outcome, estimate, suspect=False):
        metric = {"name": "solved", "outcome": outcome, "estimate": estimate, "limit": -0.06}
        metric["suspect"] = suspect
        return {"column": "tier", "value": value, "metrics": [metric]}

    many = [group(f"t{i}", "uncertain", 0.0) for i in range(12)]
    many += [group("tiny", "not_judged", 0.0), group("bad", "not_judged", -0.4, True)]
    report = {
        "verdict": "insufficient_evidence",
        "checks": [{"passed": True}],
        "metrics": [{"name": "solved", "outcome": "pass"}],
        "segments": [
            *many,
            group("near", "uncertain", -0.061),
            group("big", "uncertain", -0.08, True),
        ],
    }
    program = tmp_path / "say.mjs"
    program.write_text(
        f"import {{ nextSteps }} from {json.dumps((STATIC / 'advice.js').as_uri())};\n"
        "import { smallGroups, unprovenGroups } from "
        f"{json.dumps((STATIC / 'report-parts.js').as_uri())};\n"
        f"const report = {json.dumps(report)};\n"
        "console.log(JSON.stringify([unprovenGroups(report), smallGroups(report), "
        "nextSteps({ report })]));\n",
        encoding="utf-8",
    )
    named, small, steps = json.loads(node(program))
    assert small == ["tier: tiny", "tier: bad"]
    assert named == [*(f"tier: t{i}" for i in range(12)), "tier: near", "tier: big"]
    assert len(steps) == 1
    assert "tier: bad" in steps[0] and "tiny" not in steps[0]
    assert "tier: big" in steps[0] and "near" not in steps[0] and "limit that can" not in steps[0]
    page = (STATIC / "view-report.js").read_text(encoding="utf-8")
    assert "unprovenGroups(r)" in page and "smallGroups(r)" in page


# Just enough of a browser to build a section and read its text.
PAGE = """
class Node {
  constructor() { this.kids = []; this.dataset = {}; this.style = { setProperty() {} };
    this.classList = { add() {}, toggle() {}, remove() {} }; }
  append(...kids) { this.kids.push(...kids); }
  replaceChildren(...kids) { this.kids = kids; }
  setAttribute() {}
  addEventListener() {}
  set textContent(text) { this.kids = [text]; }
  get textContent() { return this.kids.map((k) => k?.textContent ?? String(k ?? "")).join(""); }
}
globalThis.Node = globalThis.HTMLElement = Node;
globalThis.document = { createElement: () => new Node(), createElementNS: () => new Node(),
  createTextNode: (text) => ({ textContent: text }), addEventListener() {},
  documentElement: new Node(), querySelector: () => null };
globalThis.matchMedia = () => ({ matches: false, addEventListener() {} });
globalThis.window = { addEventListener() {}, matchMedia };
globalThis.localStorage = { getItem: () => null, setItem() {} };
"""


@needs_node
@pytest.mark.parametrize("minimum", [500, 19_800], ids=["one group judged", "none judged"])
def test_the_result_page_names_groups_with_too_little_evidence(tmp_path, minimum):
    n = 20_000
    sim = grouped(simulate(n, 3, candidate_sharpness=2.0), random_groups(n, [0.98, 0.02], 1))
    report = evaluate(ArraySource(sim.data), policy_with(minimum=minimum))
    assert report.verdict is Verdict.APPROVE and "g=b (converted)" in report.summary
    shutil.copytree(STATIC, tmp_path / "static")
    page = tmp_path / "static" / "view-report.js"
    page.write_text(page.read_text(encoding="utf-8") + "\nexport { worst };\n", encoding="utf-8")
    (tmp_path / "page.mjs").write_text(PAGE, encoding="utf-8")
    program = tmp_path / "say.mjs"
    program.write_text(
        "import './page.mjs';\n"
        "const { worst, plainReason } = await import('./static/view-report.js');\n"
        "const { reader } = await import('./static/format.js');\n"
        f"const report = {json.dumps(report.to_dict())};\n"
        "const shown = worst(report, reader, [], () => {});\n"
        "console.log(plainReason({report}, [], reader));\n"
        "console.log(shown ? shown.textContent : 'nothing');\n",
        encoding="utf-8",
    )
    shown = node(program)
    assert "g: b" in shown and "Safety remains unproven" in shown


def test_small_groups_never_block_but_clear_harm_there_withholds_an_approval():
    # Versions up to 2.9.0 approved this and only said that the group lacks the evidence.
    sim = harmed_world(share=0.02)  # about 600 of 30,000
    report = evaluate(ArraySource(sim.data), policy_with(minimum=2000))
    small = report.estimates.segments[1]
    assert small.metrics[0].outcome == "not_judged"
    assert small.metrics[0].high < -0.02  # visibly bad, but below the size the policy asks for
    assert small.metrics[0].suspect
    assert report.verdict is Verdict.INSUFFICIENT
    assert "look clearly worse than their limit allows: g=b (converted)" in report.summary
    assert "1 of 2 groups lack the evidence" in report.summary


def test_a_small_group_may_look_a_little_worse_than_its_limit():
    slightly = unsupported = 0
    # At 15% exploration, 600 group rows yield about 90 effective decisions.
    # Also exercise the suspect threshold above the 100-decision floor.
    for n in (6000, 10000):
        for seed in range(40):
            report = one_harmed(seed, 0.73, minimum=2000, n=n)
            group = report.estimates.segments[1]
            small = group.metrics[0]
            assert small.outcome == "not_judged"
            beyond = (small.limit - small.estimate) / small.se
            assert small.suspect == (beyond > segments.SUSPECT_SMALL)
            if report.metric_outcomes == ("pass",):
                if group.effective_sample < segments.MIN_EFFECTIVE_SAMPLE:
                    assert report.verdict is Verdict.INSUFFICIENT
                    unsupported += 1
                elif all(c.passed for c in report.checks):
                    slightly += 0.5 < beyond < 1.64
                    assert (report.verdict is Verdict.INSUFFICIENT) == small.suspect
    assert unsupported > 0
    assert slightly >= 3


def test_harm_in_a_group_of_a_few_decisions_is_named_but_withholds_nothing():
    # A shop can have a hundred of these. Some look terrible by luck, and that would refuse it.
    sim = harmed_world(share=0.005)  # about 150 of 30,000
    report = evaluate(ArraySource(sim.data), policy_with())
    tiny = report.estimates.segments[1]
    assert tiny.decisions < segments.MIN_SUSPECT and not tiny.metrics[0].suspect
    assert report.verdict is Verdict.APPROVE
    assert "lack the evidence to be judged in full: g=b (converted)" in report.summary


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


def rare(n, seed, share, old, new, codes=None):
    """The old system rarely took action 1, and the candidate always does. `new` may be per row."""
    rng = np.random.default_rng(seed)
    action = (rng.random(n) < share).astype(int)
    bad = rng.random(n) < np.where(action == 1, new, old)
    return Batch(
        rng.normal(size=(n, 2)),
        action,
        np.where(action == 1, share, 1 - share),
        np.column_stack([rng.random(n) < 0.2, bad]).astype(float),
        np.tile([0.0, 1.0], (n, 1)),
        hash_ints(np.arange(n)),
        None if codes is None else codes.reshape(-1, 1),
        () if codes is None else (NAMES,),
    )


def rare_policy(limit, group_limit=None):
    return ReleasePolicy(
        name="rare",
        metrics=(
            Metric(name="converted", role="primary", min_improvement=-1.0),
            Metric(
                name="failed",
                role="guardrail",
                direction="decrease",
                min_improvement=limit,
                segment_min_improvement=group_limit,
            ),
        ),
        segments=Segments(columns=("g",) if group_limit is not None else ()),
        statistics=Statistics(candidate_budget=1),
    )


def test_a_rare_failure_at_its_limit_is_not_approved_too_often():
    # 0.3% fail today and 1.3% with the new model, which is exactly the limit. A lucky log shows
    # few failures and so a small standard error. That used to approve 10% instead of 5%.
    policy = rare_policy(-0.01 * 0.94)  # against the log, where 6% already took the new action
    reports = [evaluate(ArraySource(rare(10_000, s, 0.06, 0.003, 0.013)), policy) for s in SEEDS]
    # In 4,800 trials it was 4.0%; the rest is room for chance in these 300.
    assert sum(r.verdict is Verdict.APPROVE for r in reports) / len(reports) <= 0.075


def test_a_rare_failure_that_disappears_can_still_be_proven():
    policy = rare_policy(-0.01)
    report = evaluate(ArraySource(rare(40_000, 1, 0.1, 0.01, 0.0)), policy)
    assert report.verdict is Verdict.APPROVE


def test_clear_harm_in_a_group_blocks_although_the_group_has_few_events():
    # Failures rise from 0.1% to 12% for 800 users. The average hardly moves.
    verdicts, few = [], 0
    for seed in range(20):
        codes = random_groups(20_000, [96, 4], 900 + seed)
        data = rare(20_000, seed, 0.2, 0.001, np.where(codes == 1, 0.12, 0.001), codes)
        few += data.outcomes[codes == 1, 1].sum() < 20  # too few to call the group fine
        verdicts.append(evaluate(ArraySource(data), rare_policy(-0.02, -0.02)).verdict)
    assert few >= 5
    assert verdicts.count(Verdict.BLOCK) >= 18


def test_few_events_never_prove_that_a_group_is_fine():
    codes = random_groups(20_000, [9, 1], 5)
    data = rare(20_000, 5, 0.5, 0.004, 0.004, codes)
    assert 5 <= data.outcomes[codes == 1, 1].sum() < 20
    small = by_value(estimate(ArraySource(data), rare_policy(-0.02, -0.02)).segments)[("g", "b")]
    assert small.metrics[1].low > -0.02  # it looks fine
    assert small.metrics[1].outcome == "not_judged"  # and is not called that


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
