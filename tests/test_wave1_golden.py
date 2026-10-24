"""Frozen numerical contracts for golden_wave1."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from astropy.table import Table

import qsokit.catalogs.allwise as new_allwise
import qsokit.catalogs.ls_dr9 as new_ls
import qsokit.catalogs.photometry_rows as new_rows
import qsokit.catalogs.sdss as new_sdss
import qsokit.cf as new_cf
import qsokit.sed.censoring as new_censoring
import qsokit.sed.linear as new_linear
import qsokit.wise.w34_forced as new_forced
import qsokit.wise.w34_nbsupp as new_nb
from goldenutil import GoldenCase, call, same


def test_censoring_status_and_likelihood_match():
    golden = GoldenCase("wave1__censoring_status_and_likelihood_match", "")
    fluxes = [-2.0, -0.0, 0.0, 1.0, 2.999, 3.0, 3.001, np.nan, np.inf]
    sigmas = [1.0, 0.5, 0.0, -1.0, np.nan, np.inf]
    for flux in fluxes:
        for sigma in sigmas:
            for coverage in (True, False):
                for identifiable in (True, False):
                    same(
                        call(
                            new_censoring.classify,
                            flux,
                            sigma,
                            coverage=coverage,
                            identifiable=identifiable,
                        ),
                        golden("line_63_20"),
                    )
    same(
        call(new_censoring.classify, 1.0, 1.0, coverage=True, nsigma=0.0),
        golden("line_71_4"),
    )
    grid = np.linspace(-2.0, 8.0, 21)
    for kind in ("upper_limit", "blend_upper", "detection"):
        same(
            call(
                new_censoring.neg2loglike_censored,
                grid,
                kind=kind,
                fnu=1.5,
                sigma_stat=0.4,
                cal_frac=0.05,
                nsigma=3.0,
            ),
            golden("line_81_8"),
        )
    for rho in (np.nan, 0.0, 0.9, 0.91):
        same(call(new_censoring.blend_identifiable, rho, 1.0, 1.0), golden("line_92_8"))
    records = [
        {"source_id": "sdss:1-2-3", "band": "wise_w3", "status": "detection"},
        {"source_id": "sdss:1-2-3", "band": "wise_w4", "status": "no_coverage"},
        {"source_id": "desi:11", "band": "wise_w3", "status": "upper_limit"},
        {"source_id": "desi:11", "band": "wise_w4", "status": "blend_upper"},
    ]
    same(call(new_censoring.w34_constraint_audit, records), golden("line_105_4"))
    golden.finish()


def test_covering_factor_matches_including_nonfinite_rows():
    golden = GoldenCase("wave1__covering_factor_matches_including_nonfinite_rows", "")
    ld = np.array([0.0, -1.0, np.nan, 10.0, np.inf, 2.5])
    logl = np.array([45.0, 45.0, 44.0, np.nan, 46.0, 44.5])
    same(call(new_cf.log_cf, ld, logl), golden("line_115_4"))
    rng = np.random.default_rng(0)
    n = 12
    log_l5100 = rng.normal(45.0, 0.2, n)
    z = rng.uniform(0.3, 2.0, n)
    log_mbh = rng.normal(8.5, 0.3, n)
    logcf = 0.1 * log_l5100 + 0.2 * np.log10(1.0 + z) - 0.05 * log_mbh + 1.0
    logcf[0] = np.nan
    z[1] = np.nan
    same(
        call(new_cf.cf_k_coefficients, logcf, log_l5100, z, log_mbh),
        golden("line_124_4"),
    )
    same(call(new_cf.residual_cf_k, logcf, log_l5100, z, log_mbh), golden("line_127_4"))
    same(
        call(new_cf.cf_k_coefficients, logcf[:3], log_l5100[:3], z[:3], log_mbh[:3]),
        golden("line_128_4"),
    )
    coef = golden("line_136_11")
    same(
        call(new_cf.apply_cf_k, logcf, log_l5100, z, log_mbh, coef),
        golden("line_137_4"),
    )
    same(
        call(new_cf.apply_cf_k, logcf, log_l5100, z, log_mbh, coef[:3]),
        golden("line_138_4"),
    )
    golden.finish()


def test_linear_scales_and_optical_conversions_match():
    golden = GoldenCase("wave1__linear_scales_and_optical_conversions_match", "")
    for band in (0, 1, 2, 4):
        same(call(new_linear.unwise_raw_scale_jy, band), golden("line_145_8"))
        same(call(new_linear.allwise_dn_scale_jy, band), golden("line_146_8"))
    flux = np.array([1.0, -2.0, np.nan, 10.0])
    same(call(new_linear.unwise_raw_to_jy, flux, 1), golden("line_148_4"))
    same(call(new_linear.unwise_vega_mag_to_jy, flux, 0), golden("line_149_4"))
    same(call(new_linear.allwise_dn_to_jy, flux, 3), golden("line_152_4"))
    same(
        call(
            new_linear.sdss_psfflux_to_jy,
            np.array([1.0, np.nan, -3.0]),
            np.array([4.0, 1.0, 0.0]),
            np.array([0.1, 0.2, np.nan]),
            band_idx=2,
        ),
        golden("line_153_4"),
    )
    same(
        call(new_linear.desi_flux_to_jy, 12.0, 9.0, 0.03, band="r"),
        golden("line_161_4"),
    )
    same(
        call(new_linear.desi_flux_to_jy, 1.0, 1.0, 0.0, band="u"), golden("line_169_4")
    )
    lsid = (9011 << 40) + 5
    same(call(new_linear.optical_system, lsid), golden("line_173_4"))
    same(call(new_linear.optical_system, 3), golden("line_174_4"))
    same(
        call(
            new_linear.allwise_band_usable,
            flux=1.2,
            sigma=0.1,
            ph_qual="ABCU",
            cc_flags="0000",
            band_idx=2,
        ),
        golden("line_175_4"),
    )
    same(
        call(
            new_linear.sdss_optical_bands,
            psfflux=np.array([1.0, 2.0, np.nan, 4.0, 5.0]),
            psfflux_ivar=np.array([10.0, 0.0, 3.0, 4.0, 8.0]),
            extinction=np.array([0.2, 0.15, 0.1, 0.08, 0.05]),
        ),
        golden("line_184_4"),
    )
    meas = new_linear.BandMeasurement(
        band="sdss_g",
        fnu_jy=1.0,
        sigma_stat_jy=0.1,
        cal_version="v",
        source="unit",
        cal_frac=0.01,
    )
    same(call(new_linear.sigma_for_chi2, meas, include_cal=True), golden("line_199_4"))
    golden.finish()


def test_photometry_rows_align_match():
    golden = GoldenCase("wave1__photometry_rows_align_match", "")
    same(
        call(new_rows.wanted_source_ids, ["desi:11", "sdss:1-2-3"]),
        golden("line_208_4"),
    )
    same(call(new_rows.wanted_source_ids, ["desi:11", "desi:11"]), golden("line_213_4"))
    frame = pd.DataFrame(
        {"source_id": ["sdss:1-2-3", "desi:11", "desi:12"], "flux": [1.0, np.nan, 3.0]}
    )
    got = call_frame(
        new_rows.align_frame_by_source_id, frame, ["desi:11", "sdss:1-2-3"]
    )
    assert got[0] == golden("line_228_21") == "ok"
    same_frame(got[1], golden("line_229_23"))
    same(
        call(new_rows.align_frame_by_source_id, frame, ["desi:99"]),
        golden("line_230_4"),
    )
    golden.finish()


def call_frame(fn, frame, ids):
    try:
        return ("ok", fn(frame.copy(), ids))
    except Exception as exc:
        return ("err", (type(exc).__name__, exc.args))


def same_frame(got, expect) -> None:
    assert list(got.columns) == list(expect.columns)
    assert [str(x) for x in got.dtypes] == [str(x) for x in expect.dtypes]
    for column in got.columns:
        same(got[column].to_numpy(), expect[column].to_numpy())


def test_sdss_identity_and_allwise_helpers_match():
    golden = GoldenCase("wave1__sdss_identity_and_allwise_helpers_match", "")
    good = Table({"PLATE": [1, 2], "MJD": [10, 20], "FIBERID": [3, 4]})
    bad = Table({"PLATE": [1, 9], "MJD": [10, 20], "FIBERID": [3, 4]})
    same(call(new_sdss.assert_lyke_ws22_identity, good, good), golden("line_255_4"))
    same(call(new_sdss.assert_lyke_ws22_identity, good, bad), golden("line_261_4"))
    same(call(new_allwise.parse_source_id, "sdss:1-2-3"), golden("line_267_4"))
    same(
        call(new_allwise.parse_source_ids, ["desi:11", "sdss:1-2-3"]),
        golden("line_268_4"),
    )
    same(
        call(new_allwise.parse_source_ids, ["desi:11", "desi:11"]), golden("line_273_4")
    )
    same(call(new_allwise.adql_xmatch, radius_arcsec=2.0), golden("line_278_4"))
    same(call(new_allwise.chunk_bounds, 5, 2), golden("line_279_4"))
    same(call(new_allwise.chunk_bounds, -1, 2), golden("line_280_4"))
    ids = ["sdss:1-2-3", "desi:11"]
    ra = [10.0, 20.5]
    dec = [-1.0, 3.25]
    query = new_allwise.adql_xmatch()
    same(
        call(
            new_allwise.chunk_input_hash, ids, ra, dec, radius_arcsec=2.0, query=query
        ),
        golden("line_285_4"),
    )
    same(
        call(new_allwise._separations_arcsec, ra, dec, [10.001, 21.0], [-1.001, 3.0]),
        golden("line_294_4"),
    )
    xml = b'<VOTABLE><INFO name="QUERY_STATUS" value="OVERFLOW"/></VOTABLE>'
    same(call(new_allwise.votable_query_statuses, xml), golden("line_303_4"))
    same(call(new_allwise.refuse_truncated, xml), golden("line_306_4"))
    golden.finish()


def test_allwise_atomic_json_bytes_match(tmp_path: Path):
    golden = GoldenCase("wave1__allwise_atomic_json_bytes_match", "", tmp_path=tmp_path)
    rec = {"b": 1, "a": "x", "n": None}
    left = tmp_path / "a" / "row.json"
    new_allwise.write_json_atomic(left, rec)
    same(left.read_bytes(), golden("line_315_32"))
    golden.finish()


def test_ls_dr9_query_and_w34_geometry_match():
    golden = GoldenCase("wave1__ls_dr9_query_and_w34_geometry_match", "")
    same(call(new_ls.build_query, [9011 << 40, 15]), golden("line_319_4"))
    ra = np.array([10.0, 10.01, 180.0])
    dec = np.array([20.0, 20.02, -5.0])
    same(call(new_forced._radec_to_ecl, ra, dec), golden("line_322_4"))
    lam, beta = golden("line_323_16")
    same(call(new_forced._ecl_to_radec, lam, beta), golden("line_324_4"))
    same(call(new_forced._pos_angle_ecliptic, 150.0, 40.0), golden("line_325_4"))
    psf = np.arange(9, dtype=float).reshape(3, 3)
    psf = psf / psf.sum()
    same(call(new_forced.lanczos3_upsample2, psf), golden("line_330_4"))
    same(call(new_forced.render, psf, 1.2, 0.4, (4, 4)), golden("line_331_4"))
    same(call(new_nb.supp_id, "ps1", 123456789), golden("line_332_4"))
    same(call(new_nb._sep, ra, dec, ra[::-1], dec[::-1]), golden("line_333_4"))
    same(call(new_nb._near_any, ra, dec, ra[:1], dec[:1], 30.0), golden("line_334_4"))
    same(call(new_nb._nearest, ra, dec, ra[::-1], dec[::-1]), golden("line_335_4"))
    golden.finish()
