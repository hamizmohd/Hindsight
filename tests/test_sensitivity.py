"""The propensity-error bound, checked against brute force."""

from itertools import product

import numpy as np
import pytest

from hindsight.data import ArraySource
from hindsight.engine import estimate
from hindsight.sensitivity import OutcomeHistogram, analyse
from hindsight.simulate import simulate


def brute_force(w, y, factor):
    """A linear-fractional optimum lies at a corner: each weight error is 1/G or G."""
    d = np.array(list(product([1 / factor, factor], repeat=len(w))))
    values = (d * w) @ y / (d @ w)
    return values.min(), values.max()


def histogram(w, y, bins=4096):
    h = OutcomeHistogram(float(y.min()), float(y.max()), bins)
    h.add(w, y)
    return h


@pytest.mark.parametrize("factor", [1.0, 1.3, 2.0, 3.0])
@pytest.mark.parametrize("seed", range(4))
def test_bound_equals_the_brute_force_optimum(factor, seed):
    rng = np.random.default_rng(seed)
    w, y = rng.exponential(size=12), rng.normal(size=12)
    assert histogram(w, y).bounds(factor) == pytest.approx(brute_force(w, y, factor), abs=1e-9)
    binary = (y > 0).astype(float)
    assert histogram(w, binary, 2).bounds(factor) == pytest.approx(
        brute_force(w, binary, factor), abs=1e-9
    )


@pytest.mark.parametrize("bins", [1, 2, 5])
def test_coarse_bins_only_ever_widen_the_bound(bins):
    rng = np.random.default_rng(9)
    for _ in range(20):
        w, y = rng.exponential(size=10), rng.lognormal(sigma=2, size=10)
        lower, upper = histogram(w, y, bins).bounds(2.0)
        exact_low, exact_high = brute_force(w, y, 2.0)
        assert lower <= exact_low + 1e-9 and upper >= exact_high - 1e-9
        assert y.min() - 1e-9 <= lower and upper <= y.max() + 1e-9
        assert histogram(w, y, bins).bounds(1.0) == pytest.approx([(w @ y) / w.sum()] * 2)


def test_streaming_in_pieces_and_zero_weights_change_nothing():
    rng = np.random.default_rng(1)
    w, y = rng.exponential(size=1000), rng.normal(size=1000)
    w[::7] = 0
    whole = histogram(w, y).bounds(1.7)
    parts = OutcomeHistogram(float(y.min()), float(y.max()))
    for start in range(0, 1000, 99):
        parts.add(w[start : start + 99], y[start : start + 99])
    assert parts.bounds(1.7) == pytest.approx(whole)
    empty = OutcomeHistogram(0.0, 0.0)
    empty.add(np.zeros(3), np.zeros(3))
    assert empty.bounds(2.0) == (0.0, 0.0)


def test_factor_one_reproduces_snips(make_policy):
    sim = simulate(20_000, 2, candidate_sharpness=2.0)
    est = estimate(ArraySource(sim.data, batch_rows=997), make_policy())
    first = est.sensitivity.curve[0]
    assert first.factor == 1.0
    assert first.low == pytest.approx(est.metrics[0].snips.estimate, abs=1e-9)
    assert first.high == pytest.approx(est.metrics[0].snips.estimate, abs=1e-9)


def test_curve_widens_and_the_flip_factor_is_where_the_bound_crosses(make_policy):
    sim = simulate(20_000, 2, candidate_sharpness=2.0)
    s = estimate(ArraySource(sim.data), make_policy()).sensitivity
    assert s.metric == "converted" and s.requirement == 0.0 and not s.survives
    assert (len(s.curve), s.curve[-1].factor) == (41, 3.0)
    assert np.all(np.diff([p.low for p in s.curve]) < 0)
    assert np.all(np.diff([p.high for p in s.curve]) > 0)
    d = sim.data
    w = d.candidate[np.arange(20_000), d.action] / d.propensity
    h = histogram(w, d.outcomes[:, 0])
    assert h.bounds(s.flips_at)[0] - d.outcomes[:, 0].mean() == pytest.approx(0, abs=1e-6)


def test_survives_the_grid_or_is_never_met():
    y = np.repeat([0.0, 1.0], [10, 90])
    h = histogram(np.ones(100), y, 2)
    sure = analyse(h, logged_mean=0.1, sign=1.0, metric="m", requirement=0.0)
    assert sure.survives and sure.flips_at is None
    never = analyse(h, logged_mean=0.95, sign=1.0, metric="m", requirement=0.0)
    assert not never.survives and never.flips_at is None


def test_a_decrease_metric_is_signed_so_positive_is_better():
    y = np.repeat([0.0, 1.0], [80, 20])
    s = analyse(histogram(np.ones(100), y, 2), 0.3, -1.0, "complaints", 0.0)
    assert s.curve[0].low == pytest.approx(0.1)
    worst = 3 * 20 / (3 * 20 + 80 / 3)
    assert s.curve[-1].low == pytest.approx(0.3 - worst)
    assert 1 < s.flips_at < 3
