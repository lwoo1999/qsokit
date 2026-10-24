"""Frozen numerical contracts for golden_ukidss."""

from __future__ import annotations

import numpy as np
from astropy.cosmology import Planck15

import qsokit.sed.linear as new_linear
import qsokit.sed.ukidss as new
from goldenutil import GoldenCase, call, same

cosmo = Planck15
sid = "sdss:7167-56604-12"
BANDS = ("sdss_g", "sdss_r", "sdss_i", "wise_w1", "wise_w2", "wise_w3", "wise_w4")
Z = 1.05
_UKIDSS_FIELDS = (
    "kind",
    "ukidss_bands",
    "ukidss_zp_jy",
    "ukidss_a_over_ebv",
    "ukidss_cal_frac",
    "ukidss_rsr_sha256",
    "templates",
    "rsr_packaged",
    "rsr_data",
    "photometry_cal_version",
    "error_policy",
    "n_param",
    "include_cal",
    "bounds_lb",
    "bounds_ub",
    "initial_params",
    "temp_starts",
)


def test_magnitudes_and_kernels_match_golden():
    golden = GoldenCase("ukidss__magnitudes_and_kernels_match", "")
    for mag, err, band in (
        (20.0, 0.05, "ukidss_y"),
        (-99.0, 0.05, "ukidss_k"),
        (18.0, -1.0, "ukidss_j"),
        (np.nan, 0.1, "ukidss_h"),
        (17.5, 0.02, "not-a-band"),
    ):
        same(call(new.ukidss_vega_mag_to_jy, mag, err, band=band), golden("line_72_8"))
    kwargs = dict(
        ymag=20.0,
        e_ymag=0.05,
        jmag=np.nan,
        e_jmag=0.05,
        hmag=19.0,
        e_hmag=-1.0,
        kmag=18.5,
        e_kmag=0.08,
        ebv=0.03,
    )
    same(new.ukidss_yjhk_bands(**kwargs), golden("line_90_42"))
    same(
        call(
            new.ukidss_yjhk_bands,
            ymag=18.0,
            e_ymag=0.01,
            jmag=18.0,
            e_jmag=0.01,
            hmag=18.0,
            e_hmag=0.01,
            kmag=18.0,
            e_kmag=0.01,
            ebv=-0.1,
        ),
        golden("line_91_4"),
    )
    got = new.ukidss_kernel_map()
    assert list(got) == golden("line_106_24") == list(new.UKIDSS_BANDS)
    for band in new.UKIDSS_BANDS:
        same(got[band], golden("line_108_24"))
    golden.finish()


def test_ukidss_contract_hashes_packaged_rsr_and_qsokit_code():
    golden = GoldenCase(
        "ukidss__ukidss_contract_hashes_packaged_rsr_and_qsokit_code", ""
    )
    got = new.build_ukidss_model_contract(include_cal=True)
    same(list(got), golden("line_114_24"))
    for key in _UKIDSS_FIELDS:
        same(got[key], golden("line_116_23"))
    same(list(got["code_files"]), golden("line_117_38"))
    for key in got["code_files"]:
        assert got["code_files"][key] != golden("line_119_41")
    golden.finish()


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


def test_fit_without_nir_matches_golden():
    golden = GoldenCase("ukidss__fit_without_nir_matches", "")
    new_bands = tuple(
        (
            _band(new_linear.BandMeasurement, name, value)
            for name, value in zip(BANDS, golden("line_153_38"), strict=True)
        )
    )
    same(
        new.fit_source_ukidss(
            new.PilotPhotometry(sid, Z, new_bands), include_cal=True, cosmo=cosmo
        ),
        golden("line_159_8"),
        rtol=1e-3,
    )
    plain = new_linear.SourcePhotometry(source_id=sid, z=Z, bands=new_bands)
    got = call(new.fit_source_ukidss, plain, include_cal=True, cosmo=cosmo)
    assert (
        got
        == golden("line_166_11")
        == ("err", ("ContractError", ("fit_source_ukidss requires PilotPhotometry",)))
    )
    golden.finish()
