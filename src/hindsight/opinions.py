"""Second opinions: other estimators on the same log, next to the one that decides.

The verdict rests on the doubly robust estimate. It is unbiased when the logged probabilities are
right, but a few decisions with large weights can carry it. The estimators here fail in other ways:
some trust the outcome model more, some limit the large weights. Where they agree, the result does
not hang on one method. Where they differ, the pattern says what to look at. Each limit is the one
with the smallest estimated error on this log, so a limit that removes a real effect is not used.

They never change the verdict: a rule such as "most of them say yes" has no known error rate.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .data import Float
from .quantiles import t_ppf

LIMITS = np.array([1.5, 2, 3, 5, 10, 20, 50, 100, 1000])  # of the weight
FAMILIES = ("clipped", "switch", "shrinkage")
# In simulations their 90% intervals held the truth in 0% to 88% of the logs, because an interval
# does not include the bias they accept. They are shown as points.
BIASED = frozenset({*FAMILIES, "outcome_model"})
METHODS = {
    "doubly_robust": "Doubly robust (decides)",
    "clipped": "Weighting, limited",
    "switch": "Switching to the model",
    "shrinkage": "Doubly robust, limited",
    "snips": "Weighting, normalised",
    "ips": "Weighting",
    "outcome_model": "Outcome model alone",
}
DISAGREE = 0.001  # chance of calling one opinion different when it is not, over all opinions


@dataclass(frozen=True)
class Opinion:
    """Positive means better. `z` is the distance to the verdict's estimate in standard errors."""

    method: str
    estimate: float
    z: float
    differs: bool
    # Only for methods whose interval can be trusted; see BIASED.
    se: float | None = None
    low: float | None = None
    high: float | None = None
    outcome: str | None = None  # what this interval alone would say: pass | fail | uncertain
    weight_limit: float | None = None


@dataclass(frozen=True)
class Opinions:
    metric: str
    requirement: float
    opinions: tuple[Opinion, ...]  # the first one decides
    agree: bool
    finding: str


def _loo(x: Float) -> Float:
    out: Float = x.sum(axis=0) - x
    return out


class OpinionSums:
    """Sums per bucket of every estimator, for the primary metric."""

    def __init__(self, buckets: int):
        self.count = np.zeros(buckets)
        self.weight = np.zeros(buckets)
        self.outcome = np.zeros(buckets)
        self.plain = np.zeros((buckets, 3))  # doubly robust, outcome model alone, IPS
        self.limited = np.zeros((buckets, len(FAMILIES), len(LIMITS)))

    def add(self, bucket: np.ndarray, w: Float, y: Float, direct: Float, q: Float) -> None:
        """`direct` is the model's value of the candidate, `q` that of the action taken."""
        size = len(self.count)

        def total(values: Float) -> Float:
            out: Float = np.bincount(bucket, values, size).astype(np.float64)
            return out

        rest = y - q
        self.count += np.bincount(bucket, minlength=size)
        self.weight += total(w)
        self.outcome += total(y)
        model, tilted = total(direct), total(w * y)
        self.plain[:, 0] += model + total(w * rest)
        self.plain[:, 1] += model
        self.plain[:, 2] += tilted
        for t, limit in enumerate(LIMITS):
            capped = np.minimum(w, limit)
            self.limited[:, 0, t] += total(capped * y)
            self.limited[:, 1, t] += model + total(np.where(w <= limit, w, 0.0) * rest)
            square = limit * limit
            self.limited[:, 2, t] += model + total(square * w / (w * w + square) * rest)

    def result(
        self,
        metric: str,
        sign: float,
        requirement: float,
        alpha: float,
        verdict: tuple[float, float] | None = None,
    ) -> Opinions:
        """`verdict` is the range that decides, for the first opinion to show the same one."""
        used = self.count > 0
        count, n = self.count[used], float(self.count[used].sum())
        g = len(count)
        critical = float(t_ppf(1 - alpha, g - 1))
        n_loo = _loo(count)
        logged, logged_loo = self.outcome[used].sum() / n, _loo(self.outcome[used]) / n_loo

        def spread(x: Float) -> Float:
            """Jackknife standard error over the first axis."""
            out: Float = np.sqrt((g - 1) / g * ((x - x.mean(axis=0)) ** 2).sum(axis=0))
            return out

        def gains(sums: Float) -> tuple[Float, Float]:
            shape = (-1, *[1] * (sums.ndim - 1))
            point = sign * (sums.sum(axis=0) / n - logged)
            loo = sign * (_loo(sums) / n_loo.reshape(shape) - logged_loo.reshape(shape))
            return point, loo

        plain, plain_loo = gains(self.plain[used])
        limited, limited_loo = gains(self.limited[used])
        main, main_loo = float(plain[0]), plain_loo[:, 0]

        found: list[tuple[str, float, Float, float | None]] = [
            ("doubly_robust", main, main_loo, None)
        ]
        # The limit with the smallest estimated error: variance, plus the squared distance to the
        # unbiased estimate. Taking chance out of that distance chose limits that were too low.
        error = spread(limited_loo) ** 2 + (limited - main) ** 2
        for f, family in enumerate(FAMILIES):
            best = int(np.argmin(error[f]))
            found.append(
                (family, float(limited[f, best]), limited_loo[:, f, best], float(LIMITS[best]))
            )
        weight, tilted = self.weight[used], self.plain[used][:, 2]
        if weight.sum() > 0:
            w_loo = _loo(weight)
            means = np.divide(_loo(tilted), w_loo, out=np.zeros(g), where=w_loo > 0)
            point = sign * float(tilted.sum() / weight.sum() - logged)
            found.append(("snips", point, sign * (means - logged_loo), None))
        found.append(("ips", float(plain[2]), plain_loo[:, 2], None))
        found.append(("outcome_model", float(plain[1]), plain_loo[:, 1], None))

        limit = float(t_ppf(1 - DISAGREE / (2 * (len(found) - 1)), g - 1))
        opinions = []
        for method, point, loo, cap in found:
            se, gap_se = float(spread(loo)), float(spread(loo - main_loo))
            z = (point - main) / gap_se if gap_se > 1e-15 else 0.0
            low, high = point - critical * se, point + critical * se
            if method == "doubly_robust" and verdict is not None:
                low, high = verdict
            says = "pass" if low > requirement else "fail" if high < requirement else "uncertain"
            # Methods that move together show tiny gaps with great certainty. Those do not matter.
            differs = abs(z) > limit and abs(point - main) > float(spread(main_loo))
            if method in BIASED:
                opinions.append(Opinion(method, point, z, differs, weight_limit=cap))
            else:
                opinions.append(Opinion(method, point, z, differs, se, low, high, says))
        return Opinions(metric, requirement, tuple(opinions), *_finding(opinions, requirement))


def _finding(opinions: list[Opinion], requirement: float) -> tuple[bool, str]:
    main, others = opinions[0], opinions[1:]
    differ = {o.method for o in others if o.differs}
    against = {o.outcome for o in others} | {main.outcome} >= {"pass", "fail"}
    if differ & {"ips", "snips"}:
        text = (
            "Methods that should agree do not. The logged probabilities are probably wrong for "
            "some decisions, or a few decisions carry the result."
        )
    elif against:
        text = (
            "The methods are close to each other, but fall on different sides of the requirement."
        )
    elif "outcome_model" in differ:
        text = (
            "The methods agree. The outcome model alone is off, which the verdict's method "
            "corrects."
        )
    else:
        text = "All methods agree within chance."
    return not (differ - {"outcome_model"} or against), text
