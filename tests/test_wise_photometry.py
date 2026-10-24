"""Frozen numerical contracts for wise_photometry."""

from __future__ import annotations

import numpy as np
from astropy.table import Table

from goldenutil import GoldenCase, same
from qsokit.wise.photometry import (
    catalog_flux_mjy,
    measure_aperture,
    vega_mag_to_mjy,
    w3_cal_factors,
    weighted_catalog_mean_sem,
)


def test_golden_aperture_and_catalog(tmp_path):
    golden = GoldenCase("wise_photometry__aperture_and_catalog", "", tmp_path=tmp_path)
    stack = np.zeros((40, 40))
    stack[20, 20] = 80.0
    stack[5, 5] = 3.0
    same(measure_aperture(stack, "w4"), golden("line_39_41"))
    mag = np.array([14.0, 15.5, np.nan])
    same(vega_mag_to_mjy(mag, 2), golden("line_41_35"))
    flux = np.array([1.0, np.nan, 4.0, 2.0])
    log_lbol = np.array([46.0, 46.5, 47.0, 45.5])
    same(np.array(weighted_catalog_mean_sem(flux, log_lbol)), golden("line_46_8"))
    same(
        w3_cal_factors(np.array([1.0, 2.0]), np.array([1.02, np.nan])),
        golden("line_50_8"),
    )
    ra = np.array([10.0, 10.01, 12.0])
    dec = np.array([20.0, 20.0, 21.0])
    table = Table(
        {
            "RA": [10.0, 11.0],
            "DEC": [20.0, 21.0],
            "MATCH_FLAG": [1, 1],
            "W1MAG": [14.0, 15.0],
            "W2MAG": [13.5, 14.5],
            "W3MAG": [11.0, 12.0],
            "W4MAG": [8.0, 9.0],
        }
    )
    for band in range(1, 5):
        table[f"W{band}_DET_FLAG"] = [3, 1]
        table[f"W{band}_CLEAN_FLAG"] = [1, 1]
    path = tmp_path / "wise.fits"
    table.write(path, overwrite=True)
    cols = ("W1MAG", "W2MAG", "W3MAG", "W4MAG")
    same(catalog_flux_mjy(ra, dec, path, cols), golden("line_73_47"))
    golden.finish()
