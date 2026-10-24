"""Frozen numerical contracts for golden_prepare."""

from __future__ import annotations

import numpy as np
from astropy.cosmology import Planck15

import qsokit.sed.prepare as new
from goldenutil import GoldenCase, same

cosmo = Planck15


def _lyke():
    data = {
        "z": 1.0,
        "psfmag": np.array([18.0, 17.5, 17.0, 16.8, 16.6]),
        "psfmagerr": np.array([0.02, 0.02, 0.02, 0.02, 0.02]),
        "extinction": np.array([0.1, 0.08, 0.06, 0.05, 0.04]),
        "yflux": 1e-26,
        "jflux": 0.0,
        "hflux": 0.0,
        "kflux": 0.0,
        "yflux_err": 1e-27,
        "jflux_err": 0.0,
        "hflux_err": 0.0,
        "kflux_err": 0.0,
        "tmass_mag": np.array([16.0, 15.5, 15.0]),
        "tmass_err": np.array([0.1, 0.1, 0.1]),
        "W1_MAG": 15.0,
        "W2_MAG": 14.0,
        "W3_MAG": 11.0,
        "W4_MAG": -1.0,
        "W1_MAG_ERR": 0.05,
        "W2_MAG_ERR": 0.05,
        "W3_MAG_ERR": 0.1,
        "W4_MAG_ERR": 0.0,
    }
    return data


def _desi():
    return {
        "z": 1.2,
        "decam_mag": np.array([19.0, np.nan, 18.0, 17.5]),
        "decam_err": np.array([0.02, 0.02, 0.02, 0.02]),
        "uk_mag": np.array([17.0, np.nan, 16.2, 15.8]),
        "uk_err": np.array([0.05, 0.05, 0.06, 0.07]),
        "w1": 15.0,
        "w1_err": 0.05,
        "w2": 14.5,
        "w2_err": 0.05,
        "w3": 12.0,
        "w3_err": 0.2,
    }


def test_prepare_matches_golden():
    golden = GoldenCase("prepare__prepare_matches", "")
    lyke = _lyke()
    desi = _desi()
    same(new.UKIDSS_A_OVER_EBV, golden("line_63_32"))
    flux = np.array([1e-26, 2e-26, 3e-26, 4e-26])
    err = flux * 0.1
    same(new._flux_to_lum_ukidss(flux, err, 0.7, cosmo=cosmo), golden("line_68_8"))
    for include_nir in (True, False):
        same(
            new.prepare_data_from_lyke20(lyke, include_nir=include_nir, cosmo=cosmo),
            golden("line_73_12"),
        )
        same(
            new.prepare_data_from_desi(desi, include_nir=include_nir, cosmo=cosmo),
            golden("line_77_12"),
        )
    golden.finish()
