"""SED template invariants. Frozen bitwise checks live in the sibling file."""

from __future__ import annotations

import numpy as np

from qsokit.sed.models import (
    blackbody,
    disk_powlaw,
    ec_lambda_low,
    trapz_compat,
)


def test_ec_lambda_low_is_positive():
    assert isinstance(ec_lambda_low, float)
    assert ec_lambda_low > 0


def test_blackbody_follows_the_wavelength_grid():
    x = np.array([0.5, 1.0, 3.0, 10.0])
    y = blackbody(x, 1500.0, 1e46)
    assert y.shape == x.shape
    assert y.dtype == np.float64
    assert np.isfinite(y).all()
    assert np.all(y > 0)


def test_disk_powlaw_is_finite_across_the_template():
    y = disk_powlaw(np.logspace(-2, 2, 64), 1.5)
    assert y.shape == (64,)
    assert np.isfinite(y).all()


def test_flat_sed_ratio_is_ln3_over_2():
    x = np.linspace(1.0, 3.0, 200)
    sed = np.ones_like(x)
    ratio = trapz_compat(sed / x, x=x) / trapz_compat(sed, x=x)
    assert abs(ratio - np.log(3.0) / 2.0) < 1e-4


def test_wrong_integrand_ratio():
    x = np.linspace(1.0, 3.0, 200)
    sed = np.ones_like(x)
    right = trapz_compat(sed / x, x=x)
    wrong = trapz_compat(sed, x=x)
    np.testing.assert_allclose(wrong / right, 2.0 / np.log(3.0), rtol=1e-4)
