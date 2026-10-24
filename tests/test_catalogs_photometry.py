"""WISE quality flags. Frozen bitwise checks live in the sibling file."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from qsokit.catalogs.photometry import (
    W3_SNR_PROXY_MIN,
    desi_w3_snr_proxy,
    match_w3_det_clean,
    w3_det_clean,
    w3_snr_proxy,
    w12_available_from_photometry,
    w12_snr_from_photometry,
)
from qsokit.errors import ContractError
from qsokit.ids import SourceId
from qsokit.table import SOURCE_ID_COL, SourceTable


def test_w3_snr_proxy_threshold():
    # 1.086 / 0.3 = 3.62 pass; 1.086 / 0.5 = 2.17 fail
    np.testing.assert_array_equal(
        w3_snr_proxy([0.3, 0.5, np.nan]), [True, False, False]
    )


def test_desi_w3_uses_seq_index():
    mag = np.array([12.0, 12.0])
    err = np.array([0.3, 0.5])
    np.testing.assert_array_equal(
        desi_w3_snr_proxy([0, 1, -1], mag, err), [True, False, False]
    )


def test_w3_det_clean_threshold():
    det = np.array([1.0, 2.0, 3.0, 2.0])
    clean = np.array([1.0, 1.0, 1.0, 0.0])
    np.testing.assert_array_equal(w3_det_clean(det, clean), [False, True, True, False])


def test_match_w3_keeps_one_arcsec_and_clean_det():
    src_ra = np.array([0.0, 1.0, 2.0, 4.0])
    src_dec = np.zeros(4)
    wise_ra = np.array([0.0, 1.0 + 0.5 / 3600.0, 2.0 + 2.0 / 3600.0, 4.0])
    wise_dec = np.zeros(4)
    det = np.array([2.0, 2.0, 2.0, 1.0])
    clean = np.array([1.0, 1.0, 1.0, 1.0])
    got = match_w3_det_clean(src_ra, src_dec, wise_ra, wise_dec, det, clean)
    np.testing.assert_array_equal(got, [True, True, False, False])
    assert W3_SNR_PROXY_MIN == 3.0


def test_w12_from_photometry_same_rule_and_n_w12_check():
    sdss = str(SourceId.sdss(7167, 56604, 1))
    desi = str(SourceId.desi(11))
    long = pd.DataFrame(
        {
            SOURCE_ID_COL: [sdss, sdss, desi, desi],
            "band": ["wise_w1", "wise_w2", "wise_w1", "wise_w2"],
            "fnu_jy": [1.0, 1.1, 2.0, np.nan],
            "sigma_stat_jy": [0.1, 0.1, 0.2, 0.2],
        }
    )
    photo = SourceTable.from_records(
        [
            {SOURCE_ID_COL: sdss, "n_w12": 2},
            {SOURCE_ID_COL: desi, "n_w12": 2},
        ]
    )
    got = w12_available_from_photometry([sdss, desi], long=long, sources=photo)
    assert got.tolist() == [True, False]
    bad = SourceTable.from_records(
        [
            {SOURCE_ID_COL: sdss, "n_w12": 2},
            {SOURCE_ID_COL: desi, "n_w12": 1},
        ]
    )
    with pytest.raises(ContractError, match="n_w12"):
        w12_available_from_photometry([sdss, desi], long=long, sources=bad)


def _toy_long() -> pd.DataFrame:
    sdss_a = str(SourceId.sdss(7167, 56604, 1))
    sdss_b = str(SourceId.sdss(7167, 56604, 2))
    desi_a = str(SourceId.desi(11))
    desi_b = str(SourceId.desi(22))
    return pd.DataFrame(
        {
            SOURCE_ID_COL: [desi_a, sdss_a, sdss_a, desi_a, sdss_b, desi_b, sdss_a],
            "band": [
                "wise_w2",
                "wise_w1",
                "wise_w2",
                "wise_w1",
                "wise_w1",
                "wise_w2",
                "wise_w3",
            ],
            "fnu_jy": [6.0, 5.0, -3.0, 8.0, np.nan, 4.0, 99.0],
            "sigma_stat_jy": [2.0, 1.0, 1.0, 0.0, 0.5, -1.0, 1.0],
        }
    )


def test_w12_snr_alignment_and_nan_rules():
    sdss_a = str(SourceId.sdss(7167, 56604, 1))
    sdss_b = str(SourceId.sdss(7167, 56604, 2))
    desi_a = str(SourceId.desi(11))
    desi_b = str(SourceId.desi(22))
    ids = [sdss_a, sdss_b, desi_a, desi_b]
    # SDSS_A: w1=5/1, w2=-3/1. DESI_A: w1 sigma=0 -> NaN, w2=3.
    # SDSS_B: w1 fnu NaN, w2 absent. DESI_B: w2 sigma<0.
    snr_w1, snr_w2 = w12_snr_from_photometry(ids, long=_toy_long())
    assert snr_w1.tolist()[:1] == [5.0]
    assert snr_w2[0] == -3.0
    assert np.isnan(snr_w1[1]) and np.isnan(snr_w2[1])
    assert np.isnan(snr_w1[2]) and snr_w2[2] == 3.0
    assert np.isnan(snr_w1[3]) and np.isnan(snr_w2[3])
    rev_w1, rev_w2 = w12_snr_from_photometry(ids[::-1], long=_toy_long())
    assert rev_w1[-1] == 5.0 and rev_w2[-1] == -3.0
    assert np.isnan(rev_w1[0]) and np.isnan(rev_w2[0])
