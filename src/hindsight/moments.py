"""Integer consistency checks for per-user decision counts."""

from functools import cache
from math import isqrt

_EXACT_LIMIT = 32


@cache
def _reachable(slots: int, extra: int) -> int:
    """Bit k records whether at most slots positive parts sum to extra and square to k."""
    if extra == 0:
        return 1
    if slots == 0:
        return 0
    bits = 0
    for first in range(1, extra + 1):
        rest = extra - first
        bits |= _reachable(min(slots - 1, rest), rest) << (first * first)
    return bits


def feasible(n: int, d: int, q: int) -> bool:
    """Can n positive integer counts have sum d and sum of squares q?

    False proves impossibility. Large cases that pass necessary checks can still
    have gaps. Never enumerate a range proportional to an untrusted input.
    """
    if n == 0:
        return d == q == 0
    if n < 0 or d < n or (q - d) % 2:
        return False

    # Balancing a pair differing by at least two strictly lowers its squared sum.
    base, remainder = divmod(d, n)
    minimum = n * base * base + remainder * (2 * base + 1)
    maximum = (d - n + 1) ** 2 + n - 1
    if not minimum <= q <= maximum:
        return False
    if q in (minimum, maximum):
        return True
    spread = n * q - d * d
    if n == 2:  # spread is exactly the squared difference of the two counts
        return isqrt(spread) ** 2 == spread

    # For each count x, (d-x)^2 <= (n-1)(q-x^2). Thus every count lies
    # in [lower, upper]. Subtract the guaranteed baseline to shrink the search.
    radius = isqrt((n - 1) * spread)
    lower = max(1, (d - radius + n - 1) // n)
    upper = (d + radius) // n
    extra = d - n * lower
    squares = q - lower * (d + extra)
    if extra <= _EXACT_LIMIT:
        return bool(_reachable(min(n, extra), extra) & (1 << squares))

    # Concentrating as many extras as possible at the cap maximizes squared sum.
    # This catches gaps just below the maximum even with very large totals.
    cap = upper - lower
    full, tail = divmod(extra, cap)
    return squares <= full * cap * cap + tail * tail
