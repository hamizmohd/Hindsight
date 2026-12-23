"""How wrong would the logged propensities have to be to change the answer?

Suppose every true weight is the logged one times an unknown factor in [1/G, G]. The worst
self-normalised mean V solves

    sum_i w_i h(y_i - V) = 0,   h(d) = max(G d, d / G)    (upper bound; the lower one mirrors it)

and the left side falls as V grows. Outcomes are streamed into a histogram that keeps, per bin, the
total weight, the weighted outcome sum and the smallest and largest outcome. h is linear on either
side of zero, so every bin not containing V contributes exactly. For the one bin that does, the
chord of the convex h between the bin's extremes overstates it, so the bound can only be too wide,
never too narrow. It is exact when a bin holds a single value (every yes/no metric), and at G = 1
it is the SNIPS estimate.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .data import Float

BINS = 4096
MAX_FACTOR = 3.0
GRID_STEP = 0.05


@dataclass(frozen=True)
class CurvePoint:
    factor: float
    low: float  # improvement, positive is better
    high: float


@dataclass(frozen=True)
class Sensitivity:
    metric: str
    requirement: float
    flips_at: float | None  # smallest factor at which the requirement is no longer met
    survives: bool  # met even at the largest factor
    curve: tuple[CurvePoint, ...]


class OutcomeHistogram:
    """Weighted outcomes of one metric in a fixed number of bins."""

    def __init__(self, lowest: float, highest: float, bins: int = BINS):
        self.lowest = lowest
        self.width = (highest - lowest) / bins or 1.0
        self.weight = np.zeros(bins)
        self.moment = np.zeros(bins)  # sum of w * y
        self.smallest = np.full(bins, np.inf)
        self.largest = np.full(bins, -np.inf)

    def add(self, w: Float, y: Float) -> None:
        bins = len(self.weight)
        positive = w > 0  # outcomes without weight must not widen a bin
        w, y = w[positive], y[positive]
        index = np.clip(((y - self.lowest) / self.width).astype(np.int64), 0, bins - 1)
        self.weight += np.bincount(index, w, bins)
        self.moment += np.bincount(index, w * y, bins)
        np.minimum.at(self.smallest, index, y)
        np.maximum.at(self.largest, index, y)

    def bounds(self, factor: float) -> tuple[float, float]:
        """Lowest and highest self-normalised mean under weight errors up to `factor`."""
        used = self.weight > 0
        if not used.any():
            return 0.0, 0.0
        w, wy = self.weight[used], self.moment[used]
        lo, hi = self.smallest[used], self.largest[used]
        upper = _root(w, wy, lo, hi, factor)
        lower = -_root(w, -wy, -hi, -lo, factor)
        return lower, upper


def _root(w: Float, wy: Float, lo: Float, hi: Float, factor: float) -> float:
    """Largest mean: where the sum of chords of h crosses zero.

    A chord is a weight on each end of its bin, so the sum is that of h over weighted points. It is
    piecewise linear with a kink at every point, hence solved exactly rather than by search.
    """
    span = np.where(hi > lo, hi - lo, 1.0)
    share = np.where(hi > lo, np.clip((wy / w - lo) / span, 0.0, 1.0), 0.0)  # weight on the top
    points = np.concatenate([lo, hi])
    mass = np.concatenate([w * (1 - share), w * share])
    order = np.argsort(points, kind="stable")
    points, mass = points[order], mass[order]
    total, moment = np.cumsum(mass), np.cumsum(mass * points)
    # At each point t: factor times the pull of what lies above, plus 1/factor of what lies below.
    at = factor * ((moment[-1] - moment) - points * (total[-1] - total))
    at += (moment - points * total) / factor
    last = int(np.count_nonzero(at > 0))  # `at` falls, so these are the first `last` points
    if last == 0:
        return float(points[0])
    below, below_moment = total[last - 1], moment[last - 1]
    top = factor * (moment[-1] - below_moment) + below_moment / factor
    return float(top / (factor * (total[-1] - below) + below / factor))


def analyse(
    histogram: OutcomeHistogram, logged_mean: float, sign: float, metric: str, requirement: float
) -> Sensitivity:
    def point(factor: float) -> CurvePoint:
        lower, upper = histogram.bounds(factor)
        a, b = sign * (lower - logged_mean), sign * (upper - logged_mean)
        return CurvePoint(factor, min(a, b), max(a, b))

    steps = round((MAX_FACTOR - 1) / GRID_STEP)
    curve = tuple(point(round(1 + i * GRID_STEP, 2)) for i in range(steps + 1))
    flips_at = None
    met = curve[0].low > requirement
    survives = met and curve[-1].low > requirement
    if met and not survives:
        above = next(i for i, p in enumerate(curve) if p.low <= requirement)
        left, right = curve[above - 1].factor, curve[above].factor
        for _ in range(20):  # the bound is monotone in the factor
            mid = (left + right) / 2
            left, right = (mid, right) if point(mid).low > requirement else (left, mid)
        flips_at = right
    return Sensitivity(metric, requirement, flips_at, survives, curve)
