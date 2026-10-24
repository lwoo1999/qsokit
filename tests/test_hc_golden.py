"""Frozen numerical contracts for golden_hc."""

from __future__ import annotations

import numpy as np
from astropy.cosmology import Planck15

import qsokit.sed.hc as new
from goldenutil import GoldenCase, _bitwise, same

cosmo = Planck15


def test_sed_and_dust_integral_match_golden():
    golden = GoldenCase("hc__sed_and_dust_integral_match", "")
    params = golden("line_17_13")
    x = np.linspace(0.8, 8.0, 40)
    same(np.asarray(new.INITIAL_PARAMS), golden("line_19_41"))
    same(np.asarray(new.BOUNDS.lb), golden("line_20_36"))
    same(np.asarray(new.BOUNDS.ub), golden("line_21_36"))
    for got_m in new.dust_models:
        same(new.get_sed(got_m, params)(x), golden("line_23_44"))
        same(new.get_dust_sed(got_m, params)(x), golden("line_24_49"))
        same(new.integrate_dust_luminosity(got_m, params), golden("line_27_12"))
    golden.finish()


def test_fit_matches_golden():
    golden = GoldenCase("hc__fit_matches", "")
    data = {
        "z": 1.0,
        "psfmag": np.array([18.0, 17.5, 17.0, 16.8, 16.6]),
        "psfmagerr": np.array([0.02, 0.02, 0.02, 0.02, 0.02]),
        "extinction": np.array([0.1, 0.08, 0.06, 0.05, 0.04]),
        "yflux": 0.0,
        "jflux": 0.0,
        "hflux": 0.0,
        "kflux": 0.0,
        "yflux_err": 0.0,
        "jflux_err": 0.0,
        "hflux_err": 0.0,
        "kflux_err": 0.0,
        "W1_MAG": 15.0,
        "W2_MAG": 14.0,
        "W1_MAG_ERR": 0.05,
        "W2_MAG_ERR": 0.05,
    }
    got = new.fit_for_storage(data, cosmo=cosmo)
    expected = golden("line_52_14")
    if _bitwise():
        same(got, expected)
    else:
        assert int(got[6]) in range(len(new.dust_models))
        same(got[5], expected[5], rtol=1e-3)
        same(got[7], expected[7])
        assert got[5] <= expected[5] * (1 + 1e-3)
        if got[6] == expected[6]:
            same(got[:6], expected[:6], rtol=0.05)
    golden.finish()
