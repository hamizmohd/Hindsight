"""Quantiles and tail probabilities of the usual distributions.

`scipy.stats` gives the same numbers from the same functions, but loading it takes seconds, and
everyone who starts the program would wait for it. Even `scipy.special` is loaded at first use. The
server loads it as soon as its first page can be opened.
"""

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
