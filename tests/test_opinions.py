import numpy as np
import pytest

from hindsight.data import ArraySource, Batch
from hindsight.engine import estimate
from hindsight.opinions import FAMILIES, LIMITS, OpinionSums
from hindsight.simulate import simulate


def opinions(make_policy, n=20_000, seed=1, **world):
    sim = simulate(n, seed, candidate_sharpness=world.pop("candidate_sharpness", 2.0), **world)
    est = estimate(ArraySource(sim.data), make_policy())
    return sim, est, {o.method: o for o in est.opinions.opinions}


def test_the_first_opinion_is_the_one_that_decides(make_policy):
    _, est, found = opinions(make_policy)
    main = est.metrics[0]
    assert est.opinions.opinions[0].method == "doubly_robust"
    for name, theirs in (("doubly_robust", main.dr), ("ips", main.ips), ("snips", main.snips)):
        ours = found[name]
        got = (ours.estimate, ours.se, ours.low, ours.high)
        assert got == pytest.approx((theirs.estimate, theirs.se, theirs.low, theirs.high))


def test_each_formula_against_a_direct_calculation():
    rng = np.random.default_rng(3)
    n = 4000
    w, y, direct, q = rng.exponential(size=n) * 3, *rng.normal(size=(3, n))
    sums = OpinionSums(20)
    for part in np.array_split(np.arange(n), 3):
        sums.add(part % 20, w[part], y[part], direct[part], q[part])
    found = {o.method: o for o in sums.result("y", -1.0, 0.0, 0.05).opinions}

    def gain(values):
        return pytest.approx(-(values.mean() - y.mean()))

    def cap(name):
        assert found[name].weight_limit in LIMITS
        return found[name].weight_limit

    assert found["outcome_model"].estimate == gain(direct)
    assert found["clipped"].estimate == gain(np.minimum(w, cap("clipped")) * y)
    keep = np.where(w <= cap("switch"), w, 0)
    assert found["switch"].estimate == gain(direct + keep * (y - q))
    square = cap("shrinkage") ** 2
    assert found["shrinkage"].estimate == gain(direct + square * w / (w**2 + square) * (y - q))


def test_they_agree_on_a_sound_log(make_policy):
    sim, est, found = opinions(make_policy)
    assert est.opinions.agree and "agree" in est.opinions.finding
    for name in ("doubly_robust", *FAMILIES, "snips", "ips"):
        assert abs(found[name].estimate - sim.true_uplift[0]) < 5 * found["doubly_robust"].se


def test_only_methods_with_a_sound_interval_show_one(make_policy):
    _, _, found = opinions(make_policy, n=3000)
    assert {m for m, o in found.items() if o.low is not None} == {"doubly_robust", "snips", "ips"}
    assert all((o.outcome is None) == (o.low is None) for o in found.values())


def test_wrong_probabilities_make_them_differ(make_policy):
    _, est, _ = opinions(make_policy, n=60_000, propensity_error=1.0)
    assert not est.opinions.agree
    assert "probabilities are probably wrong" in est.opinions.finding


def test_a_limit_that_removes_the_effect_is_not_chosen():
    """Rare decisions with a huge weight hold all the gain."""
    n = 40_000
    w = np.where(np.arange(n) % 50 == 0, 40.0, 10 / 49)
    y = np.where(w > 1, 1.0, 0.0) * (np.random.default_rng(0).random(n) < 0.5)
    sums = OpinionSums(200)
    sums.add(np.arange(n) // 50 % 200, w, y, np.zeros(n), np.zeros(n))
    made = sums.result("y", 1.0, 0.0, 0.05)
    found = {o.method: o for o in made.opinions}
    assert all(found[f].weight_limit >= 50 for f in ("clipped", "switch"))
    assert made.agree


def test_a_limit_is_used_when_it_helps(make_policy):
    """With weak overlap, less variance is worth a little bias."""
    _, _, found = opinions(
        make_policy, n=5000, candidate_sharpness=4.0, logging_sharpness=-2.0, logging_explore=0.05
    )
    assert found["shrinkage"].weight_limit < LIMITS[-1]


def test_an_unused_action_set_does_not_divide_by_zero():
    sums = OpinionSums(4)
    sums.add(np.arange(8) % 4, np.zeros(8), np.arange(8.0), np.zeros(8), np.zeros(8))
    found = {o.method for o in sums.result("y", 1.0, 0.0, 0.05).opinions}
    assert "snips" not in found and "ips" in found


def test_batches_do_not_matter(make_policy):
    data = simulate(3000, 2, candidate_sharpness=2.0).data

    class Parts:
        actions, clustered = ArraySource(data).actions, False

        def batches(self):
            for rows in np.array_split(np.arange(3000), 7):
                yield Batch(
                    **{
                        k: v[rows] if isinstance(v, np.ndarray) else v
                        for k, v in vars(data).items()
                    }
                )

    whole = estimate(ArraySource(data), make_policy()).opinions
    parts = estimate(Parts(), make_policy()).opinions
    for a, b in zip(whole.opinions, parts.opinions, strict=True):
        assert a.weight_limit == b.weight_limit
        assert a.estimate == pytest.approx(
            b.estimate, abs=1e-4
        )  # features are scaled by the first part


def test_they_reach_the_terminal_and_the_downloads(tmp_path, monkeypatch, capsys):
    from hindsight.cli import main

    monkeypatch.chdir(tmp_path)
    assert main(["demo", "better", "--out", "."]) == 0
    files = ["--logs", "logs.csv", "--candidate", "candidate.csv", "--policy", "policy.toml"]
    assert main(["evaluate", *files, "--db", "h.db", "--report", "r.md"]) == 0
    shown = capsys.readouterr().out
    assert "Second opinions on converted: " in shown and "Weighting, normalised" in shown
    page = (tmp_path / "r.md").read_text(encoding="utf-8")
    assert "Second opinions" in page and "Outcome model alone" in page
