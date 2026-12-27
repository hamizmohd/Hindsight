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

**Amounts that differ.** `third / second` is then ruled by the few largest amounts of the whole log,
as if each of them could strike several times among the decisions that change. For the verdict on
the whole log, `amounts` therefore measures how even the amounts are, from 1 (all equal, as for
yes/no results) towards 0:

* amounts from the rest of the log count as `sqrt(third / first)`, between a typical and the largest
  one. Amounts seen where the choice changes keep their full weight, because harm hides there;
* a user with many bad results repeats a typical amount (`second / first`), not the largest one;
* the addition for whole numbers fades, as sums of different amounts are not whole numbers.

This part rests on simulations. Groups, lists and `compare` do not use it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .data import Float

ORDER = 4  # powers 0 to 3


def margin(critical: float, se: float, slope: float, even: float = 1.0) -> float:
    """The distance from the estimate to one end of its interval. `even` is 1 for equal amounts."""
    square, slope = critical * critical, max(slope, 0.0)
    half = square * slope / 2
    # Failures come in whole numbers. With only a few of them the bound above is a little short
    # below two standard errors: the last term brings it to the exact limits for a rare count.
    whole = max(4 - square, 0.0) / 3.5 * slope * even
    return half + math.sqrt(half * half + square * se * se) + whole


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


def weight_skew(sums: Float) -> float:
    """The first factor, from sums of (w - 1)^i. Their mean is zero if the logging is right."""
    return float(sums[3] / sums[2]) if sums[2] > 0 else 0.0


def between(first: Float, second: Float) -> float:
    """The first factor for two candidates, whose weights are only known as sums over cells.

    Cumulants of independent rows add up, so those of the sums are the sums of theirs.
    """
    gap = first - second
    gap = gap - gap.mean()
    return weight_skew(np.array([0.0, 0.0, (gap**2).sum(), (gap**3).sum()]))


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


def _evenness(sums: Float, apart: Float) -> Float:
    """Second over first moment, divided by third over second: 1 if all large outcomes are equal.

    One row for large and one for small outcomes. `apart` is the sum of |y|, weighted like `sums`.
    """
    n = np.where(sums[0] > 0, sums[0], 1.0)
    second = sums[2] / n - (sums[1] / n) ** 2
    first = np.stack([apart + sums[1], apart - sums[1]]) / 2 / n  # of the outcomes on one side
    third = np.stack([_ratio(sums), -_ratio(sums)]) * first
    out: Float = np.divide(second, third, out=np.ones_like(third), where=third > 0)
    return np.minimum(out, 1.0)


def amounts(everywhere: Float, local: Float, apart: Float) -> tuple[Float, Float, Float]:
    """Like `outcome_skew`, but milder on large amounts that only the rest of the log shows.

    The third result says how even the amounts behind the first two are. `apart` holds the sums of
    |y| and of (w - 1)^2 |y|, and y is measured from its mean.
    """
    sides = np.array([[1.0], [-1.0]])
    even, near_even = _evenness(everywhere, apart[0]), _evenness(local, apart[1])
    rest = np.maximum(sides * _ratio(everywhere), 0.0) * np.sqrt(even)
    near = np.maximum(sides * _ratio(local), 0.0)
    found = np.maximum(rest, near)
    return found[0], found[1], np.where(rest >= near, even, near_even)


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
    even: Float | None = None  # from `amounts`; without it, all amounts count as equal

    def joined(self, other: Skew) -> Skew:
        return Skew(
            np.maximum(self.up, other.up),
            np.maximum(self.down, other.down),
            np.maximum(self.together, other.together),
            np.maximum(self.outcomes, other.outcomes),
            np.maximum(self.weights, other.weights),
        )

    def slopes(self, weights: float, n: float, sign: float, metric: int) -> tuple[float, float]:
        """For the lower and the upper end of the improvement. `weights` is the first factor."""
        (below, _), (above, _) = self.ends(weights, n, sign, metric)
        return below, above

    def ends(
        self, weights: float, n: float, sign: float, metric: int
    ) -> tuple[tuple[float, float], tuple[float, float]]:
        """The slope and the evenness for `margin`, for the lower and the upper end."""
        even = np.ones(2) if self.even is None else self.even[:, metric]
        up = float(self.up[metric]), float(even[0])
        down = float(self.down[metric]), float(even[1])
        if sign > 0:  # the bad results are the small ones
            up, down = down, up
        # A user whose results all turn bad adds (w - 1) for each decision. With choices made anew
        # each time these average to about 1, on top of the single row. If a user always gets the
        # same choice, the large weights come together too.
        others = float(self.outcomes[metric]) - 1
        same = 1 + min(others, float(self.weights[metric]) - 1)
        size = max(same, float(self.together[metric]))
        more, less = max(weights, 0.0), max(-weights, 0.0)

        def slope(outcome: tuple[float, float], weight: float) -> tuple[float, float]:
            amount, even = outcome
            repeated = weight * (1 + (size - 1) * even) + others * even
            return amount * repeated / n, even

        below = max(slope(up, more), slope(down, less))
        return below, max(slope(down, more), slope(up, less))
