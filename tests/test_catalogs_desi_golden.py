"""Frozen numerical contracts for catalogs_desi."""

import numpy as np
import pandas as pd
import pytest
from astropy.table import Table

from goldenutil import GoldenCase, same
from qsokit.catalogs import desi as new
from qsokit.table import SourceTable
from test_catalogs_desi import _write_desi


@pytest.mark.parametrize("optional", [False, True])
def test_parent_matches(tmp_path, optional, request):
    golden = GoldenCase(
        "catalogs_desi__parent_matches", request.node.callspec.id, tmp_path=tmp_path
    )
    path = _write_desi(tmp_path)
    table = Table.read(path)
    table["Target_ID"] = np.array([2**53 + 1, 2**53 + 2], dtype=np.int64)
    table["LOGL3000"] = golden("line_27_24")
    if not optional:
        table.remove_column("LOGLEDD_RATIO")
    table.write(path, overwrite=True)
    got = new.load_desi_parent(path, log_l3000_min=golden("line_31_51")).frame
    pd.testing.assert_frame_equal(got, golden("line_33_39"), check_exact=True)
    for name in got:
        a = got[name].to_numpy()
        same(a.dtype, golden("line_36_26"))
        assert (
            np.array_equal(a, golden("line_38_30"), equal_nan=True)
            if a.dtype.kind == "f"
            else np.array_equal(a, golden("line_40_35"))
        )
    golden.finish()


def test_preselect_matches_strict_boundaries():
    golden = GoldenCase("catalogs_desi__preselect_matches_strict_boundaries", "")
    table = SourceTable(golden("line_61_24"))
    got = new.desi_preselect(
        table,
        z_lo=0.5,
        z_hi=1.5,
        log_lbol_min=golden("line_66_21"),
        snr_conti_min=golden("line_67_22"),
    )
    same(got, golden("line_70_31"))
    assert got.tolist() == [True] + [False] * 8
    stricter = new.desi_preselect(
        table,
        z_lo=0.5,
        z_hi=1.5,
        log_lbol_min=golden("line_76_21") + 2,
        snr_conti_min=golden("line_77_22"),
    )
    assert not stricter.any()
    golden.finish()


@pytest.mark.parametrize("radius", [0.1, 2.0, 3.0])
@pytest.mark.parametrize("empty", [False, True])
def test_duplicate_mask_matches(radius, empty, request):
    golden = GoldenCase(
        "catalogs_desi__duplicate_mask_matches", request.node.callspec.id
    )
    sdss_ra = [] if empty else [180.0]
    sdss_dec = [] if empty else [0.0]
    args = ([180.0, 180.0 + 2 / 3600, 10.0], [0.0] * 3, sdss_ra, sdss_dec)
    got = new.sdss_duplicate_mask(*args, radius_arcsec=radius)
    same(got.dtype, golden("line_90_24"))
    same(got, golden("line_91_31"))
    golden.finish()


def test_l3000_threshold_is_explicit(tmp_path):
    path = _write_desi(tmp_path)
    a = new.load_desi_parent(path, log_l3000_min=45.0)
    b = new.load_desi_parent(path, log_l3000_min=45.2)
    assert a.bool_mask("log_l3000_positive").tolist() == [False, True]
    assert b.bool_mask("log_l3000_positive").tolist() == [False, False]
