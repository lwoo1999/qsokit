"""Frozen numerical contracts for golden_photon."""

from __future__ import annotations

import numpy as np
from astropy.cosmology import Planck15

import qsokit.sed.photon as new
from goldenutil import GoldenCase, call, same

cosmo = Planck15


def _kernels():
    return (
        new.bass_g_kernel(),
        new.bass_r_kernel(),
        new.mzls_z_kernel(),
        *new.sdss_ugriz_kernels(),
        *new.decam_grz_kernels(),
        *new.wise_kernels(),
    )


def test_kernels_match_golden():
    golden = GoldenCase("photon__kernels_match", "")
    for got in _kernels():
        same(got, golden("line_29_18"))
        same(got.pivot_um, golden("line_30_31"))
    golden.finish()


def test_nonir_map_matches_golden():
    golden = GoldenCase("photon__nonir_map_matches", "")
    got = new.nonir_kernel_map()
    same(list(got), golden("line_36_24"))
    for key in got:
        same(got[key], golden("line_38_23"))
    golden.finish()


def _fnu(s, z, lam):
    return new.fnu_jy_from_lambda_l_lambda(s, z, lam, cosmo=cosmo)


def test_fnu_matches_golden():
    golden = GoldenCase("photon__fnu_matches", "")
    s = np.array([1e44, 2e44, 1.5e44])
    lam = np.array([0.4, 1.0, 3.4])
    same(_fnu(s, 1.2, lam), golden("line_48_28"))
    same(call(_fnu, s, 0.0, lam), golden("line_49_4"))
    golden.finish()


def test_refuse_naked_mzls_filter():
    golden = GoldenCase("photon__refuse_naked_mzls_filter", "")
    same(call(new.refuse_naked_mzls_filter, "kpzd.txt"), golden("line_53_4"))
    same(call(new.refuse_naked_mzls_filter, "kpzdccdcorr3.txt"), golden("line_54_4"))
    golden.finish()
