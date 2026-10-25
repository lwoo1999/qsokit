"""median_axis0_finite equals np.ma.median over finite members, bit for bit."""

import numpy as np
import pytest

from qsokit.fir._median import median_axis0_finite
from qsokit.fir.estimators import estimate_B
from qsokit.fir.stacking import combine_stamps_median


def _reference(values):
    med = np.ma.median(np.ma.masked_invalid(values), axis=0)
    return np.asarray(med.filled(np.nan), dtype=float)


def _reference_b(values, w):
    w = np.broadcast_to(w.reshape((-1,) + (1,) * (values.ndim - 1)), values.shape)
    keep = np.isfinite(values) & np.isfinite(w) & (w > 0)
    ratios = np.full(values.shape, np.nan)
    np.divide(values, w, out=ratios, where=keep)
    w_kept = np.where(keep, w, np.nan)
    med_r = np.ma.median(np.ma.masked_invalid(ratios), axis=0)
    med_w = np.ma.median(np.ma.masked_invalid(w_kept), axis=0)
    return np.asarray(np.ma.filled(med_r * med_w, np.nan), dtype=float)


def _cases(seed: int, count: int):
    rng = np.random.default_rng(seed)
    for trial in range(count):
        n = int(rng.integers(1, 40))
        shape = (n, int(rng.integers(1, 7)), int(rng.integers(1, 7)))
        # Rounding makes ties and zeros of both signs.
        v = rng.normal(size=shape).round(int(rng.integers(0, 3)))
        u = rng.random(shape)
        v[u < 0.15] = np.nan
        v[(u >= 0.15) & (u < 0.2)] = np.inf
        v[(u >= 0.2) & (u < 0.23)] = -np.inf
        if trial % 3 == 0:
            v[:, 0, 0] = np.nan
        if trial % 5 == 0:
            v[rng.random(shape) < 0.2] = -0.0
        if trial % 7 == 0:
            v = np.abs(v)
        yield rng, v


def test_matches_masked_median_bitwise():
    for _, v in _cases(0, 300):
        got, empty = median_axis0_finite(v)
        assert got.tobytes() == _reference(v).tobytes()
        assert np.array_equal(empty, ~np.isfinite(v).any(axis=0))


def test_stack_combines_match_masked_median_bitwise():
    for rng, v in _cases(1, 150):
        assert combine_stamps_median(v).tobytes() == _reference(v).tobytes()
        w = rng.uniform(0.2, 3.0, v.shape[0])
        w[rng.random(w.size) < 0.1] = np.nan
        w[rng.random(w.size) < 0.05] = 0.0
        assert estimate_B(v, w).tobytes() == _reference_b(v, w).tobytes()


def test_empty_member_axis_and_rank_check():
    got, empty = median_axis0_finite(np.empty((0, 2, 3)))
    assert got.shape == (2, 3) and np.isnan(got).all() and empty.all()
    with pytest.raises(ValueError):
        median_axis0_finite(np.ones(4))
