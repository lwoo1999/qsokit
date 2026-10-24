"""Frozen numerical contracts for golden_filters."""

from __future__ import annotations

import numpy as np
from astropy.cosmology import Planck15

import qsokit.sed.filters as new
from goldenutil import GoldenCase, same

cosmo = Planck15


def test_filter_curves_match_golden():
    golden = GoldenCase("filters__filter_curves_match", "")
    ug = new._Ugriz(cosmo=cosmo)
    wi = new._Wise(cosmo=cosmo)
    for got in ug.rsr:
        same(got.xs, golden("line_20_21"))
        same(got.ys, golden("line_21_21"))
    for got in wi.rsr:
        same(got.xs, golden("line_23_21"))
        same(got.ys, golden("line_24_21"))
    for got in new.get_rsr_decam():
        same(got.xs, golden("line_26_21"))
        same(got.ys, golden("line_27_21"))
    for got in new.get_rsr_ukidss():
        same(got.xs, golden("line_29_21"))
        same(got.ys, golden("line_30_21"))
    assert len(new.get_rsr_decam()) == 4
    golden.finish()


def test_mag_to_lum_matches_golden():
    golden = GoldenCase("filters__mag_to_lum_matches", "")
    ug = new._Ugriz(cosmo=cosmo)
    wi = new._Wise(cosmo=cosmo)
    mag5 = np.array([18.2, 17.4, 17.1, 16.8, 16.4])
    err5 = np.array([0.02, 0.03, 0.02, 0.04, 0.05])
    same(ug.mag_to_lum(mag5, err5, 0.8), golden("line_39_41"))
    same(ug.mag_to_lum(mag5, err5, 2.4), golden("line_40_41"))
    mag4 = np.array([15.0, 14.2, 12.5, 9.0])
    err4 = np.array([0.02, 0.03, 0.05, 0.08])
    same(wi.mag_to_lum(mag4, err4, 1.1), golden("line_43_41"))
    same(new.decam_mag_to_lum(mag4, err4, 1.5, cosmo=cosmo), golden("line_46_8"))
    same(new._lum_distance_cm(1.5, cosmo=cosmo), golden("line_48_49"))
    golden.finish()


def test_filter_constants_match_golden():
    golden = GoldenCase("filters__filter_constants_match", "")
    for name in (
        "wave_decam",
        "zeropoint_decam",
        "zeropoint_decam_unc",
        "ukidss_zp_jy",
        "wave_ukidss",
        "freq_ukidss",
    ):
        same(getattr(new, name), golden("line_60_33"))
    same(new._Ugriz.wavelength, golden("line_61_32"))
    same(new._Ugriz.AB_correction, golden("line_62_35"))
    same(new._Wise.wavelength, golden("line_63_31"))
    same(new._Wise.zeropoint, golden("line_64_30"))
    golden.finish()
