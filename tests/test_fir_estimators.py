"""Frozen numerical contracts for fir_estimators."""

from __future__ import annotations

import numpy as np
import pytest
from astropy.cosmology import Planck18

from goldenutil import GoldenCase, same
from qsokit.fir.estimators import (
    bolometric_flux_from_inverse_lbol,
    err16_84,
    estimate_B,
    estimator_stat_with_bootstrap,
    member_draw_rows,
    shared_bootstrap_draws,
    stack_image,
    weights_bolometric_flux,
)
from qsokit.fir.stacking import bootstrap_flux, combine_stamps_median


def test_cosmo_is_required():
    log_lbol = np.array([46.0])
    z = np.array([1.0])
    with pytest.raises(TypeError):
        weights_bolometric_flux(log_lbol, z)
    with pytest.raises(TypeError):
        bolometric_flux_from_inverse_lbol(10.0 ** (-log_lbol), z)


def test_golden_estimators_match():
    golden = GoldenCase("fir_estimators__estimators_match", "")
    log_lbol = np.array([45.2, 46.0, 47.1])
    z = np.array([0.4, 1.2, 2.5])
    w = weights_bolometric_flux(log_lbol, z, cosmo=Planck18)
    same(w, golden("line_47_13"))
    inv = 10.0 ** (-log_lbol)
    same(bolometric_flux_from_inverse_lbol(inv, z, cosmo=Planck18), golden("line_51_8"))
    values = np.array([[1.0, np.nan], [3.0, 4.0], [np.inf, 2.0]])
    ww = np.array([1.0, 0.0, 2.0])
    same(estimate_B(values, ww), golden("line_56_34"))
    rng = np.random.default_rng(4)
    stamps = rng.normal(size=(6, 5, 5))
    stamps[0, 1, 1] = np.nan
    w_bol = np.array([1.0, 2.0, 4.0, 0.5, np.nan, 3.0])
    same(stack_image(stamps, "A"), golden("line_62_36"))
    same(stack_image(stamps, "median"), golden("line_63_41"))
    same(
        stack_image(stamps, "legacy", weights=np.arange(1.0, 7.0)), golden("line_66_8")
    )
    same(stack_image(stamps, "B", w_bol=w_bol), golden("line_69_47"))
    same(combine_stamps_median(stamps), golden("line_71_41"))
    draws = shared_bootstrap_draws(8, 5, seed=11)
    same(draws, golden("line_74_17"))
    kept = np.array([0, 2, 5])
    member_draws = shared_bootstrap_draws(6, 4, seed=2)
    rows = member_draw_rows(member_draws, kept)
    same(len(rows), golden("line_79_24"))
    for got in rows:
        same(got, golden("line_81_19"))
    catalog = np.array([1.0, 2.0, np.nan, 4.0, 8.0, 3.0])
    draw_rows = member_draw_rows(shared_bootstrap_draws(6, 12, seed=9), np.arange(6))
    point, err = estimator_stat_with_bootstrap(catalog, w_bol, draw_rows, "B")
    same(np.array([point, err]), golden("line_89_34"))
    sample = [1.0, 2.0, np.nan, 4.0]
    same(np.array(err16_84(sample)), golden("line_91_38"))
    golden.finish()


def test_golden_nonlegacy_bootstrap_matches():
    golden = GoldenCase("fir_estimators__nonlegacy_bootstrap_matches", "")
    rng = np.random.default_rng(7)
    boot = rng.normal(1.0, 0.2, (6, 21, 21))
    boot[:, 10, 10] += np.arange(6)
    w = np.linspace(0.5, 1.5, 6)
    draws = [np.array([0, 1, 1, 2, 4, 5]), np.array([2, 2, 3, 3, 4, 0])]

    def _boot(got, exp):
        same(np.asarray(got[0]), golden("line_104_34"))
        same(got[1], golden("line_105_22"))

    _boot(
        bootstrap_flux(boot, w, "160um", n_boot=2, draws=draws, estimator="A"),
        golden("line_109_8"),
    )
    _boot(
        bootstrap_flux(
            boot,
            w,
            "100um",
            n_boot=2,
            draws=draws,
            estimator="B",
            w_bol=np.arange(1.0, 7.0),
        ),
        golden("line_121_8"),
    )
    golden.finish()
