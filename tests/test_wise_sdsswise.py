"""Frozen numerical contracts for wise_sdsswise."""

from __future__ import annotations

import numpy as np
import pandas as pd
from astropy.table import Table

from goldenutil import GoldenCase, same
from qsokit.wise.sdsswise import (
    assign_phot_tiles,
    dedupe_matches,
    ivar_to_sigma_nmgy,
    neighbor_tiles,
    nmgy_to_jy,
    phot_tile_url,
)


def _atlas() -> Table:
    out = Table()
    out["coadd_id"] = ["center", "east", "far"]
    out["ra"] = [100.0, 101.5, 120.0]
    out["dec"] = [20.0, 20.0, 20.0]
    return out


def test_golden_sdsswise():
    golden = GoldenCase("wise_sdsswise__sdsswise", "")
    atlas = _atlas()
    ra = np.array([100.1, 100.0])
    dec = np.array([20.0, 20.2])
    got_id, got_sep = assign_phot_tiles(ra, dec, atlas)
    same(got_id, golden("line_38_34"))
    same(got_sep, golden("line_39_35"))
    same(neighbor_tiles("center", atlas, max_deg=2.5), golden("line_40_59"))
    nmgy = np.array([1.0, -2.0, np.nan])
    ivar = np.array([4.0, 0.0, 1.0])
    same(nmgy_to_jy(nmgy), golden("line_45_44"))
    same(ivar_to_sigma_nmgy(ivar), golden("line_47_34"))
    same(phot_tile_url("abc"), golden("line_49_35"))
    wide = pd.DataFrame(
        {
            "source_id": ["desi:1", "desi:1", "desi:2"],
            "sep_arcsec": [0.4, 0.1, 0.2],
            "tile": ["a", "b", "a"],
        }
    )
    for band in ("w1", "w2", "w3", "w4"):
        wide[f"{band}_nanomaggies"] = [1.0, 2.0, -3.0]
        wide[f"{band}_nanomaggies_ivar"] = [4.0, 1.0, 0.0]
        wide[f"{band}_mag"] = [14.0, 13.0, 15.0]
        wide[f"{band}_mag_err"] = [0.1, 0.2, 0.3]
        wide[f"{band}_prochi2"] = [1.0, 1.0, 1.0]
        wide[f"{band}_pronpix"] = [10.0, 10.0, 10.0]
        wide[f"{band}_profracflux"] = [0.9, 0.8, 0.7]
        wide[f"{band}_npix"] = [12.0, 12.0, 12.0]
    got = dedupe_matches(wide)
    pd.testing.assert_frame_equal(got, golden("line_68_39"))
    from qsokit.wise.sdsswise import matches_to_long

    pd.testing.assert_frame_equal(matches_to_long(got), golden("line_71_56"))
    golden.finish()
