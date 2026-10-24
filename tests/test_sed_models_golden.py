"""Frozen numerical contracts for sed_models."""

from __future__ import annotations

import numpy as np

import qsokit.sed.models as new
from goldenutil import GoldenCase, same


def test_ec_lambda_low_matches():
    golden = GoldenCase("sed_models__ec_lambda_low_matches", "")
    assert type(new.ec_lambda_low) is golden("line_23_38")
    same(new.ec_lambda_low, golden("line_24_32"))
    golden.finish()


def test_ec_matches_inside_and_outside_the_curve():
    golden = GoldenCase("sed_models__ec_matches_inside_and_outside_the_curve", "")
    xs = np.array(
        [0.0001, 0.05, new.ec_lambda_low, 0.2, 0.55, 1.0, 2.2, 10.0, 1000.0],
        dtype=float,
    )
    same(new.ec(xs), golden("line_32_22"))
    same(new.ec(1.0), golden("line_33_23"))
    golden.finish()


def test_disk_powlaw_matches():
    golden = GoldenCase("sed_models__disk_powlaw_matches", "")
    x = np.logspace(-3, 3, 401)
    same(new.disk_powlaw(x, 2.5), golden("line_38_35"))
    same(new.disk_powlaw(1.0, 1.0), golden("line_39_37"))
    for lx in np.linspace(-8.0, 3.0, 80):
        same(new.disk_powlaw_(float(lx)), golden("line_41_43"))
    golden.finish()


def test_blackbody_matches():
    golden = GoldenCase("sed_models__blackbody_matches", "")
    x = np.array([0.1, 0.5, 1.0, 3.4, 12.0, 100.0])
    with np.errstate(over="ignore"):
        for temp in (50.0, 500.0, 1500.0, 2000.0):
            for lbol in (1e44, 1e46, 1e48):
                same(new.blackbody(x, temp, lbol), golden("line_51_52"))
        same(new.blackbody(1.0, 1200.0, 1e45), golden("line_52_48"))
    golden.finish()


def test_trapz_compat_matches():
    golden = GoldenCase("sed_models__trapz_compat_matches", "")
    x = np.linspace(1.0, 3.0, 200)
    sed = np.ones_like(x)
    same(new.trapz_compat(sed / x, x), golden("line_58_40"))
    same(new.trapz_compat(sed, x=x), golden("line_59_38"))
    golden.finish()


def test_dust_models_match_on_the_tabulated_grid_and_a_finer_one():
    golden = GoldenCase(
        "sed_models__dust_models_match_on_the_tabulated_grid_and_a_finer_one", ""
    )
    assert len(new.dust_models) == golden("line_63_35") == 3
    for got in new.dust_models:
        grid = golden("line_65_15")
        same(got(grid), golden("line_66_25"))
        fine = golden("line_67_15")
        same(got(fine), golden("line_68_25"))
    golden.finish()
