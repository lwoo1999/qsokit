"""Frozen numerical contracts for golden_parallel_fit."""

from __future__ import annotations

import numpy as np
import pandas as pd
from astropy.cosmology import Planck15

import qsokit.sed.linear as new_linear
import qsokit.sed.parallel_fit as new
from goldenutil import GoldenCase, same

cosmo = Planck15
sid = "sdss:7167-56604-12"
_SCIENCE = (
    "source_id",
    "status",
    "success",
    "nband",
    "n_optical",
    "n_ir",
    "ndof",
    "include_cal",
    "dust_model",
    "optimizer_status",
    "worker_ok",
    "error_policy",
)


def _phot(linear):
    bands = (
        linear.BandMeasurement(
            band="sdss_g",
            fnu_jy=1.0,
            sigma_stat_jy=0.1,
            cal_version="test",
            source="dr16q_psfflux",
            cal_frac=0.01,
        ),
        linear.BandMeasurement(
            band="wise_w1",
            fnu_jy=2.0,
            sigma_stat_jy=0.1,
            cal_version="test",
            source="unwise_catalog",
            cal_frac=0.01,
        ),
    )
    return linear.SourcePhotometry(source_id=sid, z=1.05, bands=bands)


def _science(row: dict) -> dict:
    return {key: row[key] for key in _SCIENCE}


def test_fail_row_and_compare_match_golden():
    golden = GoldenCase("parallel_fit__fail_row_and_compare_match", "")
    new_phot = _phot(new_linear)
    got = new.worker_fail_row(
        new_phot, include_cal=True, error="RuntimeError: trial", elapsed_s=0.0
    )
    same(_science(got), golden("line_67_28"))
    assert got["worker_error"] == golden("line_68_34") == "RuntimeError: trial"
    frame = pd.DataFrame(
        [
            {
                "source_id": sid,
                "status": "ok",
                "success": True,
                "nband": 2,
                "n_optical": 1,
                "n_ir": 1,
                "ndof": -3,
                "include_cal": True,
                "dust_model": 0,
                "optimizer_status": 1,
                "temp_at_lo_bound": False,
                "temp_at_hi_bound": False,
                "jac_rank": 2,
                "n_trial_error": 0,
                "n_trial_accepted": 1,
                "z": 1.05,
                "chi2": 1.0,
                "chi2_stat": 1.0,
                "jac_condition": float("inf"),
                "disk_amp": 0.0,
                "dust_temp": 1000.0,
                "dust_lbol": 45.0,
                "av_smc": 0.0,
                "av_physical": 0.0,
                "cold_dust": 1.0,
                "log_l5100": 44.0,
                "l_dust_1to3": 1.0,
                "log_cf": -1.0,
            }
        ]
    )
    same(new.compare_result_frames(frame, frame), golden("line_103_54"))
    golden.finish()


def test_fit_one_record_science_matches_golden():
    golden = GoldenCase("parallel_fit__fit_one_record_science_matches", "")
    new_phot = _phot(new_linear)
    got = new.fit_one_record(new_phot, True, cosmo=cosmo)
    same(_science(got), golden("line_113_28"))
    for key in new.FLOAT_COMPARE:
        if key in got:
            same(np.asarray(got[key]), golden("line_116_31"))

    def boom(_phot, *, include_cal=True):
        raise RuntimeError("trial exploded")

    got_boom = new.fit_one_record(new_phot, True, fit_fn=boom, cosmo=cosmo)
    same(_science(got_boom), golden("line_125_33"))
    assert got_boom["success"] is False
    assert "RuntimeError" in got_boom["worker_error"]
    golden.finish()
