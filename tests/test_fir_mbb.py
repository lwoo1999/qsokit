"""Frozen numerical contracts for fir_mbb."""

from __future__ import annotations

import numpy as np
import pytest
from astropy.cosmology import Planck18

from goldenutil import GoldenCase, same
from qsokit.fir.mbb import (
    ALL_BANDS_9,
    distances_m,
    eval_sed_zmix,
    fit_one_bin_9band_agn_template_zmix,
    luminosities,
    mbb_flux_mjy,
    mbb_flux_mjy_members,
    mbb_flux_mjy_zmix,
    predicted_flux_9band,
    residuals_from_saved_params,
    sed_flux_mjy_members,
)

BETA = 2.0
TEMPLATE = 0


def test_paper_kwargs_are_required():
    with pytest.raises(TypeError):
        mbb_flux_mjy(250.0, 25.0, 8.5, 1.0, 1e26)
    with pytest.raises(TypeError):
        luminosities(25.0, 8.5)
    z = np.array([1.0, 1.2])
    with pytest.raises(TypeError):
        sed_flux_mjy_members(
            250.0, 25.0, 8.5, 45.0, z, beta_cold=BETA, template_idx=TEMPLATE
        )
    with pytest.raises(TypeError):
        distances_m([z], np.array([True]))
    with pytest.raises(TypeError):
        predicted_flux_9band(
            25.0,
            8.5,
            45.0,
            [z],
            [np.array([1.0, 1.0])],
            beta_cold=BETA,
            template_idx=TEMPLATE,
        )
    with pytest.raises(TypeError):
        fit_one_bin_9band_agn_template_zmix(
            np.ones(9),
            np.ones(9),
            [z] * 9,
            [np.array([1.0, 1.0])] * 9,
            beta_cold=BETA,
            template_idx=TEMPLATE,
            n_mc=0,
        )


def test_mbb_matches_frozen():
    golden = GoldenCase("fir_mbb__mbb_matches", "")
    z = np.array([0.8, 1.5])
    w = np.array([1.0, 2.0])
    dl = Planck18.luminosity_distance(z).to("m").value
    same(mbb_flux_mjy(250.0, 25.0, 8.5, 1.2, float(dl[0]), BETA), golden("line_94_8"))
    same(
        mbb_flux_mjy_zmix(ALL_BANDS_9[4:], 25.0, 8.5, z, dl, w, BETA),
        golden("line_98_8"),
    )
    same(
        mbb_flux_mjy_members(ALL_BANDS_9[4:], 30.0, 8.0, z, dl, BETA),
        golden("line_102_8"),
    )
    same(np.array(luminosities(25.0, 8.5, BETA)), golden("line_105_49"))
    q_tot, q_cold, q_nuc = eval_sed_zmix(
        np.array([100.0, 250.0, 500.0]),
        25.0,
        8.5,
        44.0,
        z,
        w,
        beta_cold=BETA,
        template_idx=TEMPLATE,
        cosmo=Planck18,
    )
    same(q_tot, golden("line_121_17"))
    same(q_cold, golden("line_122_18"))
    same(q_nuc, golden("line_123_17"))
    members = sed_flux_mjy_members(
        250.0, 25.0, 8.5, 44.0, z, beta_cold=BETA, template_idx=TEMPLATE, cosmo=Planck18
    )
    for got in members:
        same(got, golden("line_136_19"))
    ok = np.array([False, True])
    q_d = distances_m([np.array([]), z], ok, cosmo=Planck18)
    same(q_d[0], golden("line_141_30"))
    same(q_d[1], golden("line_142_18"))
    flux = np.full(9, np.nan)
    err = np.full(9, np.nan)
    z_list = [np.array([])] * 9
    w_list = [np.array([])] * 9
    for j, lam in enumerate(ALL_BANDS_9):
        if lam < 100:
            continue
        flux[j] = mbb_flux_mjy_zmix(lam, 25.0, 8.5, z, dl, w, BETA)
        err[j] = 0.05 * flux[j]
        z_list[j] = z
        w_list[j] = w
    same(
        predicted_flux_9band(
            25.0,
            8.5,
            44.0,
            z_list,
            w_list,
            beta_cold=BETA,
            template_idx=TEMPLATE,
            cosmo=Planck18,
        ),
        golden("line_166_8"),
    )
    same(
        predicted_flux_9band(
            25.0,
            8.5,
            44.0,
            z_list,
            w_list,
            estimator="A",
            beta_cold=BETA,
            template_idx=TEMPLATE,
            cosmo=Planck18,
        ),
        golden("line_180_8"),
    )
    got = fit_one_bin_9band_agn_template_zmix(
        flux,
        err,
        z_list,
        w_list,
        beta_cold=BETA,
        template_idx=TEMPLATE,
        n_mc=2,
        cosmo=Planck18,
        seed=1,
    )
    same(got, golden("line_196_15"), rtol=1e-3)
    resid = residuals_from_saved_params(
        flux,
        err,
        err,
        z_list,
        w_list,
        got["Td"],
        got["logMd"],
        got["log10_A_agn"],
        beta_cold=BETA,
        template_idx=TEMPLATE,
        cosmo=Planck18,
    )
    frozen_resid = golden("line_213_17")
    # The noiseless cold-only fit has pulls of order 1e-8. Compare differences
    # in units of the fitted error to avoid dividing by a near-zero residual.
    # Keep the bound to 1e-9 sigma, also for the residual in flux units.
    for actual, expected in zip(resid["bands"], frozen_resid["bands"], strict=True):
        fit_error = expected["fit_err_mJy"]
        same(
            actual.pop("resid_mJy"),
            expected.pop("resid_mJy"),
            rtol=0,
            atol=1e-9 * fit_error if fit_error is not None else 0,
        )
        same(actual.pop("pull_fit"), expected.pop("pull_fit"), rtol=0, atol=1e-9)
    same(resid, frozen_resid, rtol=1e-3)
    golden.finish()
