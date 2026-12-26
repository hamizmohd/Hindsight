"""Quantiles and tail probabilities of the usual distributions.

`scipy.stats` gives the same numbers from the same functions, but loading it takes seconds, and
everyone who starts the program would wait for it. Even `scipy.special` is loaded at first use. The
server loads it as soon as its first page can be opened.
"""

import math
from typing import Any


def load() -> Any:
    from scipy import special

    return special


def t_ppf(q: float, df: float) -> float:
    return float(load().stdtrit(df, q))


def t_sf(x: float, df: float) -> float:
    return float(load().stdtr(df, -x))


def norm_ppf(q: float) -> float:
    return float(load().ndtri(q))


def f_sf(x: float, df1: float, df2: float) -> float:
    return float(load().fdtrc(df1, df2, max(x, 0.0)))


def chi2_sf(x: float, df: float) -> float:
    return float(load().chdtrc(df, max(x, 0.0)))


def betaln(a: Any, b: Any) -> Any:
    return load().betaln(a, b)


def expit(x: Any) -> Any:
    return load().expit(x)


def harm_margin(critical: float, se: float, rate: float, inflation: float) -> float:
    """How far a yes/no metric may be worse than its estimate, as a score interval.

    A candidate that is lucky with a rare problem shows few cases and so a small standard error,
    exactly when it looks good. So the variance is taken at the bound, not at the estimate: the
    bound ``d`` solves ``d^2 = critical^2 (se^2 + inflation (v(rate + d) - v(rate)))`` with
    ``v(p) = p (1 - p)``. ``rate`` is how often the bad result happens under the candidate, and
    ``inflation`` is what one unit of ``v`` adds to the squared error, 1 / n without weights.
    For common results this is the usual ``critical * se``, and it is never less.
    """
    h = min(max(rate, 0.0), 1.0)
    z2 = critical * critical
    a, b = 1 + z2 * inflation, z2 * inflation * (1 - 2 * h)
    return max(critical * se, (b + math.sqrt(b * b + 4 * a * z2 * se * se)) / (2 * a))
