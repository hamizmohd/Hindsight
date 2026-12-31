"""Independent checks of the synthetic calibration targets used by stress.py."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
from stress import Customers


def test_large_customers_threshold_accounts_for_clipping():
    # Before clipping, a symmetric effect averages to zero. For a customer at 5%
    # a gain of ten points is possible but a loss of ten points is not.
    world = Customers(0, rate=0.05, level=0, equal=3, effect=0.1, logged=0.3)
    rng = np.random.default_rng(84322)
    normal = rng.normal(size=500_000) * world.effect
    ordinary = (np.clip(0.05 + normal, 0, 1) + np.clip(0.05 - normal, 0, 1)).mean() / 2
    expected = 0.7 * (0.48 * 0.075 + 0.52 * ordinary - 0.05)
    assert world.truth == pytest.approx(expected, abs=0.0001)
    assert world.data(1)[1].metrics[0].min_improvement == world.truth


def test_large_customers_integrates_both_kinds_of_customer():
    world = Customers(0, effect=0.1, equal=3)
    # Independent simulation with paired positive and negative preferences.
    rng = np.random.default_rng(20045)
    level = np.clip(rng.normal(0.2, 0.05, 300_000), 0.01, 0.99)
    effect = np.where(rng.random(len(level)) < 0.48, 0.1, rng.normal(0, 0.1, len(level)))
    change = 0.5 * (np.clip(level + effect, 0, 1) + np.clip(level - effect, 0, 1)) - level
    assert world.truth == pytest.approx(0.7 * change.mean(), abs=0.00005)
    assert Customers(1.2, effect=0.15, rate=0.5).truth == 0
    assert Customers(1.2).truth == 0
