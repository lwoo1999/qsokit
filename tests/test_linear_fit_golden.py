"""Frozen numerical contracts for golden_linear_fit."""

from __future__ import annotations

from astropy.cosmology import Planck15

import qsokit.sed.linear as new_linear
import qsokit.sed.linear_fit as new_lf
import qsokit.sed.models as new_models
import qsokit.sed.photon as new_photon
from goldenutil import GoldenCase, same

cosmo = Planck15
sid = "sdss:7167-56604-12"

BANDS = ("sdss_g", "sdss_r", "sdss_i", "wise_w1", "wise_w2", "wise_w3", "wise_w4")
Z = 1.05


def _band(cls, name, fnu):
    source = "dr16q_psfflux"
    if name in {"wise_w1", "wise_w2"}:
        source = "unwise_catalog"
    elif name in {"wise_w3", "wise_w4"}:
        source = "allwise_dn"
    return cls(
        band=name,
        fnu_jy=float(fnu),
        sigma_stat_jy=max(abs(float(fnu)) * 0.02, 1e-06),
        cal_version="test",
        source=source,
        cal_frac=0.01,
    )


def _phot(linear, bands):
    return linear.SourcePhotometry(source_id=sid, z=Z, bands=tuple(bands))


def test_model_fnu_and_cache_match_golden():
    golden = GoldenCase("linear_fit__model_fnu_and_cache_match", "")
    params = golden("line_47_13")
    new_map = new_photon.nonir_kernel_map()
    new_k = tuple(new_map[b] for b in BANDS)
    for got_m in new_models.dust_models:
        same(
            new_lf.model_fnu_jy(params, Z, new_k, got_m, cosmo=cosmo),
            golden("line_56_12"),
        )
        got_cache = new_lf.SourceModelCache(Z, new_k, cosmo=cosmo)
        same(got_cache.model_fnu_jy(params, got_m), golden("line_62_12"))
        same(new_lf.derived_from_params(params, got_m), golden("line_66_12"))
    golden.finish()


def test_fit_source_matches_golden():
    golden = GoldenCase("linear_fit__fit_source_matches", "")
    params = golden("line_71_13")
    new_bands = [
        _band(new_linear.BandMeasurement, n, v)
        for n, v in zip(BANDS, golden("line_83_71"), strict=True)
    ]
    new_phot = _phot(new_linear, new_bands)
    same(new_lf.fit_source(new_phot, cosmo=cosmo), golden("line_89_8"), rtol=1e-3)
    same(
        new_lf.residual_jacobian(
            new_phot, params, new_models.dust_models[0], cosmo=cosmo
        ),
        golden("line_95_8"),
        rtol=1e-3,
        atol=1e-5,
    )
    golden.finish()
