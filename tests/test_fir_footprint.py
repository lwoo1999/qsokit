"""Frozen numerical contracts for fir_footprint."""

from __future__ import annotations

import numpy as np
import pytest
from astropy.io import fits
from astropy.wcs import WCS

from goldenutil import GoldenCase, same
from qsokit.fir.footprint import contains, wcs_in_bounds

STAMP = 5.0
NAN_MAX = 0.5
ZERO_MAX = 0.5


def _write_map(path, data, crval=(180.0, 0.0), cdelt_arcsec=15.0):
    npix = data.shape[0]
    wcs = WCS(naxis=2)
    wcs.wcs.crpix = [npix / 2 + 0.5, npix / 2 + 0.5]
    cdelt = cdelt_arcsec / 3600.0
    wcs.wcs.cdelt = [-cdelt, cdelt]
    wcs.wcs.crval = list(crval)
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    fits.PrimaryHDU(np.asarray(data, dtype=float), header=wcs.to_header()).writeto(
        path, overwrite=True
    )


def test_stamp_settings_and_maps_are_required():
    with pytest.raises(TypeError):
        contains(np.array([180.0]), np.array([0.0]), maps=[])
    with pytest.raises(TypeError):
        wcs_in_bounds(np.array([180.0]), np.array([0.0]))


def test_golden_footprint(tmp_path):
    golden = GoldenCase("fir_footprint__footprint", "", tmp_path=tmp_path)
    blank = tmp_path / "blank.fits"
    filled = tmp_path / "filled.fits"
    _write_map(blank, np.zeros((80, 80)))
    _write_map(filled, np.ones((80, 80)))
    ra = np.array([180.0, 10.0])
    dec = np.array([0.0, 80.0])
    kwargs = dict(
        maps=[filled, blank],
        stamp_arcmin=STAMP,
        nan_max_frac=NAN_MAX,
        zero_max_frac=ZERO_MAX,
    )
    same(wcs_in_bounds(ra, dec, maps=[filled, blank]), golden("line_63_8"))
    same(contains(ra, dec, **kwargs), golden("line_65_39"))
    serial = contains(np.full(4, 180.0), np.full(4, 0.0), n_proc=1, **kwargs)
    pooled = contains(np.full(4, 180.0), np.full(4, 0.0), n_proc=2, **kwargs)
    same(serial, pooled)
    same(serial, golden("line_70_16"))
    golden.finish()
