"""How far luck shrinks a standard error, and the interval that allows for it.

A standard error is measured on the same log as the estimate. When the results that decide are rare
or a few of them are large, a lucky log shows fewer of them: the estimate looks good and its error
looks small, both at once. The usual interval is then too short exactly where it matters.

Across logs, the measured squared error falls by `third / second` for each unit the estimate is too
good, where these are the cumulants of what one user adds to the estimate. So the bound `d` solves

    d^2 = critical^2 (se^2 + slope d)

which is the usual `critical * se` for a slope of zero, and never less (`margin` adds a little more
for whole numbers). For a yes/no result where
one action is always taken this is the score interval. The slope has three factors:

* **weights**: `sum (w - 1)^3 / sum (w - 1)^2`. An outcome counts `w - 1` times in the improvement,
  so luck matters most where the candidate prefers what the log rarely shows;
* **outcomes**: the same ratio for the distance from their mean. For a yes/no result with the rate
  `p` it is `1 - 2 p`, for money it is about the size of the large amounts;
* **clumps**: results of one user come together, which makes each stroke of luck larger.

The factors are measured apart, because a lucky log lacks just the decisions where they meet: a bad
outcome with a large weight. It still shows the weights of the one and the outcomes of the others.

Their product is right only if outcomes do not depend on the weight. If the candidate does harm just
where the log rarely shows its action, a few large weights carry all of the harm, while the first
factor is an average over all of them. So the slope is also measured directly, as the third over
the second sum of `(w - 1) (y - mean)`, as if the log had missed some results at its largest
weight: as many as can be missing with the error rate of the test, which is `-log(alpha)`. That
many matter only if they could change the slope. If enough results with large weights were seen,
they hardly do. The larger of both slopes is used.

A second kind of luck needs no rare result. If one customer makes a quarter of all decisions, the
error is measured with a few values only, however long the log is. `freedom` counts them, and the
critical value comes from the t distribution with so many degrees of freedom.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .data import Float
from .quantiles import load

ORDER = 4  # powers 0 to 3


def margin(critical: float, se: float, slope: float) -> float:
    """The distance from the estimate to one end of its interval."""
    square, slope = critical * critical, max(slope, 0.0)
    half = square * slope / 2
    # Failures come in whole numbers. With only a few of them the bound above is a little short
    # below two standard errors: the last term brings it to the exact limits for a rare count.
    whole = max(4 - square, 0.0) / 3.5 * slope
    return half + math.sqrt(half * half + square * se * se) + whole


def freedom(count: Float, together: float, alike: float = 1.0) -> float:
    """With how many equal values a standard error over these buckets is measured.

    One bucket's part of the variance grows with its decisions as far as each has its own luck, and
    with their square as far as they share the habits of a customer. `together`, the variance over
    that of single decisions, says how much there is of each. For normal sums, Satterthwaite's
    count is `(sum parts)^2 / sum parts^2`. That is too strict here: a customer who decides the
    estimate also decides its error, so their ratio cannot get large. Twice that count, and never
    more than for decisions with luck of their own, kept 5% in every case of benchmarks/stress.py
    with large customers but one: three equal ones with opposite tastes, about 11%. With users of
    similar size it changes nothing.

    That holds if each decision was drawn anew. If a customer always got the same action, the
    whole customer is a single draw, and only once that count keeps 5%. `alike`, the clumping of
    the weights, tells the two apart: 1 for new draws, and about the size of a customer otherwise.
    """
    share = count / count.sum()
    square = float(share @ share)
    part = share + max(together - 1.0, 0.0) * share**2 / square
    shared = (1 + 1 / max(alike, 1.0)) * float(part.sum()) ** 2 / float(part @ part)
    return min(max(shared, 1.0), max(1 / square, 1.0), len(count) - 1.0)


def cluster_scale(count: Float, alpha: float) -> float:
    """Stress uncertainty in the variance using the effective customer count.

    Empty buckets matter for the collision correction. Treat the traffic as
    equally sized independent normal units for this sensitivity calculation.
    The upper variance endpoint relative to the ML estimate is n/chi2(n-1).
    """
    effective = max(2.0, float(count.sum()) / busy(count))
    if effective >= 400:
        return 1.0
    quantile = float(load().gammaincinv((effective - 1) / 2, alpha / 2)) * 2
    return math.sqrt(effective / quantile)


def tail_padding(size: float, exposure: float, n: float, alpha: float) -> float:
    """Stress a missing extreme at peak directional distance from weight one."""
    return float(missed(alpha) * max(0.0, exposure) * size / n)


class AmountStress:
    """Measure a common tail scenario before the candidate selects any rows."""

    def __init__(self, metrics: int):
        self.events = np.zeros(metrics, dtype=np.int64)
        self.total = np.zeros(metrics)
        self.square = np.zeros(metrics)

    def add(self, values: Float) -> None:
        active = values != 0
        logs = np.log(np.abs(values), where=active, out=np.zeros_like(values, dtype=float))
        self.events += active.sum(axis=0)
        self.total += logs.sum(axis=0)
        self.square += (logs * logs).sum(axis=0)

    def size(self, j: int, n: int, span: float, alpha: float) -> float:
        """Also stress the lognormal third/second moment ratio for zero-heavy amounts."""
        events = int(self.events[j])
        if span <= 0 or events < 2 or events * 2 >= n:
            return span
        mean = float(self.total[j]) / events
        variance = (float(self.square[j]) - events * mean**2) / (events - 1)
        log_size = min(mean + 2.5 * variance, math.log(span) - math.log(alpha))
        return max(span, math.exp(log_size))


class BinaryExposure:
    """Stress rare failures or successes wherever the candidate changes action.

    In a two-action log even rows where the new action was NOT taken tell us
    its propensity. For more actions we only know the total for all alternatives.
    A high ratio for that total implies at least one ratio that high.
    """

    def __init__(self) -> None:
        # Group changes by powers of two of the excess propensity ratio.
        self.mass = np.zeros(64)
        self.peak = np.zeros(64)
        self.propensity = 1.0

    def add(self, logged: Float, candidate: Float) -> None:
        gain = candidate - logged
        chance = np.where(gain >= 0, logged, 1 - logged)
        shifted = np.abs(gain)
        # Certain actions are also checked by the ordinary unsupported-mass rule.
        ratio = shifted / np.maximum(chance, 1e-18)
        bins = np.maximum(np.frexp(ratio)[1], 0)
        self.mass += np.bincount(bins, shifted, minlength=len(self.mass))
        highest = int(np.argmax(ratio))
        if ratio[highest] > self.peak.max():
            self.propensity = float(chance[highest])
        np.maximum.at(self.peak, bins, ratio)

    def allowance(self, alpha: float, cluster_size: float) -> float:
        """How much gain could a handful of missed adverse results remove?

        Allocate -log(alpha) hypothetical observations to the highest ratios
        first. No context can lose more than its entire shifted probability
        mass. The peak within each bin errs on the conservative side.
        """
        remaining = missed(alpha) * cluster_size
        total = 0.0
        for j in np.flatnonzero(self.peak)[::-1]:
            lost = min(float(self.mass[j]), remaining * float(self.peak[j]))
            total += lost
            remaining -= lost / float(self.peak[j])
            if remaining <= 0:
                break
        return total


def busy(count: Float) -> float:
    """How many decisions the user behind an average decision has, from the decisions per bucket.

    That is the sum of squares over the users, divided by the sum. Users fall into buckets by
    chance, so the squares of the buckets hold it, on top of the square of the average bucket.
    """
    n, buckets = float(count.sum()), len(count)
    if n <= 0 or buckets < 2:
        return 1.0
    return max(1.0, float(((count - n / buckets) ** 2).sum()) / n * buckets / (buckets - 1))


def powers(weight: Float, outcomes: Float) -> Float:
    """Sums of w^i y^j over the rows, for i and j up to 3: 4 x 4 x metrics."""
    w = weight[None] ** np.arange(ORDER)[:, None]
    out = np.empty((ORDER, ORDER, outcomes.shape[1]))
    for m in range(outcomes.shape[1]):
        out[:, :, m] = w @ (outcomes[:, m, None] ** np.arange(ORDER))
    return out


def excess(table: Float) -> Float:
    """From sums of w^i y^j to sums of (w - 1)^i y^j. The first axis is i."""
    zero, one, two, three = table
    out = np.stack([zero, one - zero, two - 2 * one + zero, three - 3 * two + 3 * one - zero])
    # A candidate that repeats the log has weights of 1. What is left of them is rounding.
    out[2:] = np.where(out[2, :1] > 1e-9 * two[:1], out[2:], 0.0)
    return out


@dataclass(frozen=True)
class Weights:
    """What the weights of a log say, with x for a weight minus 1 and u for a distance from the
    mean outcome."""

    skew: float  # the first factor
    square: Float  # sums of (x u)^2, one per metric
    cube: Float  # sums of (x u)^3
    largest: float  # the largest x
    # The same for the other side, when two candidates are compared. A single one has none: what it
    # avoids has an x of at least -1 and was logged often, so nothing of it is easily missed.
    other: float | None = None

    @staticmethod
    def of(shifted: Float, mean: Float, largest: float) -> Weights:
        """`shifted` as from `excess`, the mean of its y, and the largest weight."""
        skew = weight_skew(shifted[:, 0, 0])
        two, three = shifted[2], shifted[3]
        square = two[2] - 2 * mean * two[1] + mean**2 * two[0]
        cube = three[3] - 3 * mean * three[2] + 3 * mean**2 * three[1] - mean**3 * three[0]
        if not shifted[2, 0, 0] > 0:  # a candidate that repeats the log
            largest = 1.0
        return Weights(skew, np.maximum(square, 0.0), cube, max(largest - 1, 0.0))

    def missing(
        self, metric: int, sign: int, high: float, low: float, events: float
    ) -> tuple[float, float]:
        """The slope if results that push the estimate up (or down, for -1) were missed.

        `high` and `low` are the size of large and of small outcomes, see `outcome_skew`. The second
        answer is the one that matters here: of two candidates, either can have the largest weight.
        """
        if sign < 0:
            high, low = low, high
        size, which = self.largest * high, high
        if self.other is not None and (opposite := self.other * low) >= size:
            size, which = opposite, low if opposite > size else max(high, low)
        square = float(self.square[metric]) + events * size**2
        cube = sign * float(self.cube[metric]) + events * size**3
        return (cube / square if square > 0 else 0.0), which


def missed(alpha: float) -> float:
    """How many expected results a log can lack completely with the chance `alpha`."""
    return -math.log(alpha)


def weight_skew(sums: Float) -> float:
    """The first factor, from sums of (w - 1)^i. Their mean is zero if the logging is right."""
    return float(sums[3] / sums[2]) if sums[2] > 0 else 0.0


def between(first: Float, second: Float, largest: tuple[float, float], square: Float) -> Weights:
    """For two candidates, whose weights are only known as sums over cells.

    Cumulants of independent rows add up, so those of the sums are the sums of theirs. `largest`
    is the largest weight of each, and `square` is the sum of the squares that single rows add to
    the difference, one per metric.
    """
    gap = first - second
    # Where both choose alike, large weights cancel out. The cells show how far.
    above = min(largest[0], max(float(gap.max()), 0.0))
    below = min(largest[1], max(float(-gap.min()), 0.0))
    gap = gap - gap.mean()
    skew = weight_skew(np.array([0.0, 0.0, (gap**2).sum(), (gap**3).sum()]))
    return Weights(skew, square, np.zeros_like(square), above, below)


def _ratio(sums: Float) -> Float:
    """Third over second central moment, from sums of x^0 to x^3 on the first axis."""
    n = np.where(sums[0] > 0, sums[0], 1.0)
    mean, two, three = sums[1] / n, sums[2] / n, sums[3] / n
    second = two - mean**2
    third = three - 3 * mean * two + 2 * mean**3
    # What is left after subtracting nearly equal numbers is no spread.
    known = second > 1e-12 * two
    out: Float = np.divide(third, second, out=np.zeros_like(second), where=known)
    return out


def outcome_skew(everywhere: Float, local: Float) -> tuple[Float, Float]:
    """Towards large and towards small outcomes, from sums of y^0 to y^3.

    `local` sums count each row by (w - 1)^2, so they describe the decisions that matter most. The
    larger answer is used: the local one can lack the very outcomes this is about.
    """
    found = np.stack([_ratio(everywhere), _ratio(local)])
    return np.maximum(found.max(axis=0), 0.0), np.maximum(-found.min(axis=0), 0.0)


def clumping(sums: Float, count: Float, squares: Float) -> Float:
    """How many decisions act as one: the variance between buckets over that of single rows.

    `sums` holds one row per bucket, and `squares` is the sum of each decision's square.
    """
    buckets, n = len(count), count.sum()
    mean = sums.sum(axis=0) / n
    seen = ((sums - mean * count[:, None]) ** 2).sum(axis=0) * buckets / (buckets - 1)
    single = squares - n * mean**2
    out: Float = np.divide(seen, single, out=np.ones_like(seen), where=single > 0)
    return np.maximum(out, 1.0)


@dataclass(frozen=True)
class Skew:
    """The outcome and clump factors, one value per metric."""

    up: Float  # towards large outcomes
    down: Float  # towards small outcomes
    together: Float  # clumping of what each decision adds to the estimate
    outcomes: Float  # clumping of the outcomes, whatever was chosen
    weights: Float  # clumping of the weights

    def joined(self, other: Skew) -> Skew:
        return Skew(
            np.maximum(self.up, other.up),
            np.maximum(self.down, other.down),
            np.maximum(self.together, other.together),
            np.maximum(self.outcomes, other.outcomes),
            np.maximum(self.weights, other.weights),
        )

    def slopes(
        self, weights: Weights, n: float, sign: float, metric: int, alpha: float
    ) -> tuple[float, float]:
        """For the lower and the upper end of the improvement. `alpha` is the error of each."""
        up, down = float(self.up[metric]), float(self.down[metric])
        # The estimate looks too good if results are missing that push the outcome the bad way.
        bad = -1 if sign > 0 else 1
        (lower, worse), (upper, better) = (
            weights.missing(metric, s, up, down, missed(alpha)) for s in (bad, -bad)
        )
        if sign > 0:  # the bad results are the small ones
            up, down = down, up
        # A user whose results all turn bad adds (w - 1) for each decision. With choices made anew
        # each time these average to about 1, on top of the single row. If a user always gets the
        # same choice, the large weights come together too.
        others = float(self.outcomes[metric]) - 1
        same = 1 + min(others, float(self.weights[metric]) - 1)
        size = max(same, float(self.together[metric]))
        skew = weights.skew
        more, less = max(skew, 0.0) * size + others, max(-skew, 0.0) * size + others
        return (
            max(up * more, down * less, lower * size + worse * others) / n,
            max(down * more, up * less, upper * size + better * others) / n,
        )
