"""Frozen numerical contracts for catalogs_photometry."""

from __future__ import annotations

import numpy as np
import pandas as pd

from goldenutil import GoldenCase, same
from qsokit.catalogs import photometry as new
from qsokit.table import SOURCE_ID_COL

NAMES = (
    "W12_BANDS",
    "W3_SNR_FACTOR",
    "W3_SNR_PROXY_MIN",
    "WISE_MATCH_ARCSEC",
    "desi_w3_snr_proxy",
    "match_w3_det_clean",
    "w12_available_from_photometry",
    "w12_snr_from_photometry",
    "w3_det_clean",
    "w3_snr_proxy",
)


def _outcome(fn, *args, **kwargs):
    try:
        return ("ok", fn(*args, **kwargs))
    except Exception as exc:
        return ("err", type(exc).__name__, exc.args)


def test_w3_flags_match():
    golden = GoldenCase("catalogs_photometry__w3_flags_match", "")
    err = np.array([0.0, -0.2, 0.3, 0.362, np.nan, np.inf, 1.086 / 3.0])
    same(new.w3_snr_proxy(err), golden("line_62_39"))
    det = np.array([0.0, 1.0, 2.0, 2.0, np.nan, 5.0])
    clean = np.array([1.0, 1.0, 1.0, 0.0, 1.0, 1.0])
    same(new.w3_det_clean(det, clean), golden("line_65_46"))
    mag = np.array([12.0, 0.0, np.nan, 15.0])
    e_mag = np.array([0.2, 0.2, 0.2, 0.5])
    seq = np.array([0, 1, 2, 3, -1, 99, 3])
    same(new.desi_w3_snr_proxy(seq, mag, e_mag), golden("line_71_8"))
    golden.finish()


def test_match_w3_matches():
    golden = GoldenCase("catalogs_photometry__match_w3_matches", "")
    src_ra = np.array([0.0, 1.0, 2.0, 4.0, 6.0])
    src_dec = np.array([0.0, 0.0, 10.0, -5.0, 0.0])
    wise_ra = np.array([0.0, 1.0 + 0.4 / 3600.0, 2.0, 4.0, 6.0 + 2.0 / 3600.0])
    wise_dec = np.array([0.0, 0.0, 10.0 + 0.2 / 3600.0, -5.0, 0.0])
    det = np.array([2.0, 3.0, 2.0, 1.0, 4.0])
    clean = np.array([1.0, 1.0, 0.0, 1.0, 1.0])
    same(
        new.match_w3_det_clean(src_ra, src_dec, wise_ra, wise_dec, det, clean),
        golden("line_84_8"),
    )
    same(
        new.match_w3_det_clean(
            src_ra, src_dec, wise_ra, wise_dec, det, clean, radius_arcsec=0.1
        ),
        golden("line_90_8"),
    )
    golden.finish()


def _ids_and_long():
    ids = ["sdss:7167-56604-1", "desi:00011", "sdss:7167-56604-2", "desi:22"]
    long = pd.DataFrame(
        {
            SOURCE_ID_COL: [
                "desi:11",
                "sdss:7167-56604-1",
                "sdss:7167-56604-1",
                "desi:00011",
                "sdss:7167-56604-2",
                "desi:22",
                "sdss:7167-56604-1",
                "desi:11",
            ],
            "band": [
                "wise_w2",
                "wise_w1",
                "wise_w2",
                "wise_w1",
                "wise_w1",
                "wise_w2",
                "wise_w3",
                "wise_w1",
            ],
            "fnu_jy": [6.0, 5.0, -3.0, 8.0, np.nan, 4.0, 99.0, 1.0],
            "sigma_stat_jy": [2.0, 1.0, 1.0, 0.0, 0.5, -1.0, 1.0, 0.2],
        }
    )
    return (ids, long)


def test_w12_arrays_match_including_nan_positions():
    golden = GoldenCase(
        "catalogs_photometry__w12_arrays_match_including_nan_positions", ""
    )
    ids, long = _ids_and_long()
    got1, got2 = new.w12_snr_from_photometry(ids, long=long)
    same(got1, golden("line_131_22"))
    same(got2, golden("line_132_22"))
    sources = pd.DataFrame(
        {
            SOURCE_ID_COL: [
                "sdss:7167-56604-1",
                "desi:11",
                "sdss:7167-56604-2",
                "desi:22",
            ],
            "n_w12": [2, 2, 1, 1],
        }
    )
    same(
        new.w12_available_from_photometry(ids, long=long, sources=sources),
        golden("line_146_8"),
    )
    same(new.w12_available_from_photometry(ids[::-1], long=long), golden("line_150_8"))
    golden.finish()


def test_contract_errors_match():
    golden = GoldenCase("catalogs_photometry__contract_errors_match", "")
    ids, long = _ids_and_long()
    missing = long.drop(columns=["fnu_jy"])
    got = _outcome(new.w12_snr_from_photometry, ids, long=missing)
    same(got, golden("line_159_18"))
    bad_sources = pd.DataFrame(
        {
            SOURCE_ID_COL: [
                "sdss:7167-56604-1",
                "desi:11",
                "sdss:7167-56604-2",
                "desi:22",
            ],
            "n_w12": [2, 1, 1, 1],
        }
    )
    got = _outcome(
        new.w12_available_from_photometry, ids, long=long, sources=bad_sources
    )
    same(got, golden("line_177_18"))
    no_count = bad_sources.drop(columns=["n_w12"])
    got = _outcome(new.w12_available_from_photometry, ids, long=long, sources=no_count)
    same(got, golden("line_183_18"))
    golden.finish()
