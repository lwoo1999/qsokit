"""Frozen numerical contracts for wise_tiles."""

from __future__ import annotations

import numpy as np
from astropy.io import fits
from astropy.table import Table
from astropy.wcs import WCS

from goldenutil import GoldenCase, same
from qsokit.wise.tiles import ensure_unwise_tiles, load_atlas, tile_fits


def test_golden_tiles_do_not_download(tmp_path):
    golden = GoldenCase("wise_tiles__tiles_do_not_download", "", tmp_path=tmp_path)
    wcs = WCS(naxis=2)
    wcs.wcs.crpix = [2.5, 2.5]
    wcs.wcs.cdelt = [-1.0, 1.0]
    wcs.wcs.crval = [180.0, 0.0]
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    tid = "1800p000"
    tile = tmp_path / tid
    tile.mkdir()
    img = np.ones((4, 4))
    for band in ("w3", "w4"):
        fits.PrimaryHDU(img, header=wcs.to_header()).writeto(
            tile / f"unwise-{tid}-{band}-img-m.fits"
        )
    atlas = Table()
    atlas["coadd_id"] = [tid]
    atlas["ra"] = [180.0]
    atlas["dec"] = [0.0]
    atlas.write(tmp_path / "allsky-atlas.fits", overwrite=True)
    got = load_atlas(tmp_path)
    same(list(got["coadd_id"]), golden("line_40_36"))
    same(np.asarray(got["ra"]), golden("line_41_49"))
    same(tile_fits(tmp_path, tid, "w3"), golden("line_42_45"))
    got_dirs = ensure_unwise_tiles(
        [180.0], [0.0], search_dirs=[tmp_path], dest_dir=tmp_path / "dest"
    )
    same(got_dirs, golden("line_49_23"))
    golden.finish()
