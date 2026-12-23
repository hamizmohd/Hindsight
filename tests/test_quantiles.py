"""The quick quantiles must equal the ones they replaced."""

import numpy as np
import pytest
from scipy import special, stats

from hindsight import quantiles as q


@pytest.mark.parametrize("p", [1e-6, 0.025, 0.5, 0.9, 0.9995])
@pytest.mark.parametrize("df", [1, 7, 199])
def test_same_numbers_as_scipy_stats(p, df):
    assert q.norm_ppf(p) == pytest.approx(stats.norm.ppf(p), rel=1e-12, abs=1e-12)
    assert q.t_ppf(p, df) == pytest.approx(stats.t.ppf(p, df), rel=1e-12, abs=1e-12)
    x = 4 * p
    assert q.t_sf(x, df) == pytest.approx(stats.t.sf(x, df), rel=1e-12)
    assert q.chi2_sf(x, df) == pytest.approx(stats.chi2.sf(x, df), rel=1e-12)
    assert q.f_sf(x, 3, df) == pytest.approx(stats.f.sf(x, 3, df), rel=1e-12)


def test_helpers():
    values = np.array([-3.0, 0.0, 2.5])
    assert np.array_equal(q.expit(values), special.expit(values))
    assert q.betaln(2.5, 7) == special.betaln(2.5, 7)
