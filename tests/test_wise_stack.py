"""Frozen numerical contracts for wise_stack."""

from __future__ import annotations

import numpy as np
import pytest
from astropy.io import fits
from astropy.wcs import WCS

from goldenutil import GoldenCase, same
from qsokit.wise.stack import (
    bootstrap_aperture,
    cut_stamps,
    stack_bin,
    stack_bins_from_tiles,
)

STAMP = 60
N_BOOT = 8


def _wcs():
    wcs = WCS(naxis=2)
    wcs.wcs.crpix = [100.5, 100.5]
    wcs.wcs.cdelt = np.array([-2.75, 2.75]) / 3600.0
    wcs.wcs.crval = [180.0, 0.0]
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    return wcs


def test_stamp_size_and_bootstrap_count_are_required():
    img = np.ones((20, 20))
    wcs = _wcs()
    ra = np.array([180.0])
    dec = np.array([0.0])
    with pytest.raises(TypeError):
        cut_stamps(img, wcs, ra, dec)
    with pytest.raises(TypeError):
        bootstrap_aperture(np.ones((2, 4, 4)), np.ones(2), "w3")
    with pytest.raises(TypeError):
        stack_bin(img, wcs, ra, dec, [46.0], "w3")
    with pytest.raises(TypeError):
        stack_bins_from_tiles([], ".", "out.csv")


def test_golden_stack(tmp_path):
    golden = GoldenCase("wise_stack__stack", "", tmp_path=tmp_path)
    wcs = _wcs()
    img = np.ones((200, 200))
    img[100, 100] = 40.0
    ra, dec = wcs.all_pix2world([100, 104], [100, 100], 0)
    ra = np.asarray(ra, dtype=float)
    dec = np.asarray(dec, dtype=float)
    same(cut_stamps(img, wcs, ra, dec, STAMP), golden("line_77_8"))
    phot = stack_bin(img, wcs, ra, dec, [46.0, 46.2], "w3", stamp_pix=STAMP)
    got = {k: v for k, v in phot.items() if k != "stacked"}
    same(got, golden("line_83_15"))
    same(phot["stacked"], golden("line_84_27"))
    stamps = np.stack([img[70:130, 70:130], img[70:130, 74:134]])
    same(
        bootstrap_aperture(stamps, np.ones(2), "w3", n_boot=N_BOOT, seed=4),
        golden("line_88_8"),
    )
    tid = "1800p000"
    tile = tmp_path / tid
    tile.mkdir()
    fits.PrimaryHDU(img, header=wcs.to_header()).writeto(
        tile / f"unwise-{tid}-w3-img-m.fits"
    )
    fits.PrimaryHDU(img, header=wcs.to_header()).writeto(
        tile / f"unwise-{tid}-w4-img-m.fits"
    )
    dest = tmp_path / "out.csv"
    stack_bins_from_tiles(
        [(ra, dec, np.ones(2))], tmp_path, dest, n_boot=4, stamp_pix=STAMP
    )
    same(dest.read_text(), golden("line_110_31"))
    golden.finish()
