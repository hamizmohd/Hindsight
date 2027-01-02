"""Compare exposure checks against independent enumeration of positive counts."""

from itertools import combinations_with_replacement

import pytest

from hindsight.moments import feasible


def test_integer_minimum_excludes_the_fractional_solution():
    assert not feasible(100, 150, 226)
    assert not feasible(100, 150, 248)
    assert feasible(100, 150, 250)  # fifty ones and fifty twos
    assert feasible(100, 150, 252)


@pytest.mark.parametrize("n", range(1, 8))
def test_matches_all_small_partitions(n):
    for extra in range(11):
        d = n + extra
        actual = {
            sum(x * x for x in counts)
            for counts in combinations_with_replacement(range(1, extra + 2), n)
            if sum(counts) == d
        }
        for q in range(max(actual) + 3):
            assert feasible(n, d, q) == (q in actual), (n, d, q)


def test_empty_and_invalid_inputs():
    assert feasible(0, 0, 0)
    assert not feasible(0, 1, 1)
    assert not feasible(0, 0, 2)
    assert not feasible(-1, 0, 0)
    assert not feasible(5, 4, 4)
    assert not feasible(4, 6, 11)


def test_large_totals_use_exact_integer_arithmetic():
    assert feasible(2**53, 2**53, 2**53)
    assert not feasible(2**52, 2**52 + 2, 2**52 + 4)
    assert feasible(2, 70_000_000, 10_000_000**2 + 60_000_000**2)
    assert not feasible(2, 70_000_000, 10_000_000**2 + 60_000_000**2 + 2)
    # A uniform offset leaves the same holes between attainable squared sums.
    offset = 10_000_000
    shifted = 3 * offset**2 + 12 * offset
    assert not feasible(3, 3 * offset + 6, shifted + 16)
    assert feasible(3, 3 * offset + 6, shifted + 18)


def test_large_gap_below_maximum():
    n, extra = 100, 1_000_000
    maximum = (extra + 1) ** 2 + n - 1
    assert feasible(n, n + extra, maximum)
    assert not feasible(n, n + extra, maximum - 2)
    assert feasible(n, n + extra, extra**2 + 4 + n - 2)
