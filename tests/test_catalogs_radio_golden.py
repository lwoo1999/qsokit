"""Frozen numerical contracts for catalogs_radio."""

import numpy as np
import pytest
from astropy.table import Table

from _catalog_equivalence import outcome
from goldenutil import GoldenCase, same
from qsokit.catalogs import radio as new


@pytest.fixture(autouse=True)
def _clear_caches():
    new.clear_catalog_cache()
    yield
    new.clear_catalog_cache()


@pytest.mark.parametrize("survey", ["first", "vlass"])
@pytest.mark.parametrize("empty", [False, True])
def test_masks_match(tmp_path, survey, empty, request):
    golden = GoldenCase(
        "catalogs_radio__masks_match", request.node.callspec.id, tmp_path=tmp_path
    )
    path = tmp_path / "radio.fits"
    cols = golden("line_34_11")
    if empty:
        cols = golden("line_40_15")
    Table(cols).write(path)
    ra = golden("line_43_9")
    dec = golden("line_53_10")
    kwargs = golden("line_54_13")
    if survey == "vlass":
        kwargs["snr_min"] = golden("line_56_28")
    got = getattr(new, f"apply_{survey}_rq_filter")(
        golden("line_57_52"), golden("line_57_56"), **golden("line_57_63")
    )
    same(got, golden("line_59_14"))
    same(
        getattr(new, f"apply_{survey}_rq_filter")(ra, dec, **kwargs),
        golden("line_61_71"),
    )
    golden.finish()


def test_missing_catalog_matches(tmp_path):
    golden = GoldenCase(
        "catalogs_radio__missing_catalog_matches", "", tmp_path=tmp_path
    )
    path = tmp_path / "absent.fits"
    same(
        outcome(
            new.apply_first_rq_filter,
            [180.0],
            [0.0],
            catalog_path=path,
            radius_arcsec=golden("line_71_22"),
        ),
        golden("line_72_9"),
    )
    golden.finish()


def test_coordinate_selection_matches(tmp_path):
    golden = GoldenCase(
        "catalogs_radio__coordinate_selection_matches", "", tmp_path=tmp_path
    )
    path = tmp_path / "coords.fits"
    Table(
        {"RA": [180.0, 181.0, 182.0], "DEC": [0.0, 1.0, 2.0], "SNR": [4.9, 5.0, np.nan]}
    ).write(path)
    a = new._load_coords(path, snr_col="SNR", snr_min=golden("line_80_54"))
    same(a.ra.deg, golden("line_82_19"))
    same(a.dec.deg, golden("line_83_20"))
    golden.finish()
