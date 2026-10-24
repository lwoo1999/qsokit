"""Frozen numerical contracts for catalogs_photometry_rows."""

import numpy as np
import pandas as pd
import pytest

from _catalog_equivalence import outcome
from goldenutil import GoldenCase, same
from qsokit.catalogs import photometry_rows as new
from test_catalogs_photometry_rows import (
    LS_A,
    LS_B,
    SDSS_A,
    SDSS_B,
    SID_A,
    SID_B,
    TID_A,
    TID_B,
    _opt_fits,
    _sdss_fits,
    _w12_fits,
)


@pytest.mark.parametrize("order", [[SDSS_B, SDSS_A], [SDSS_A], []])
def test_sdss_rows_match(tmp_path, order, request):
    golden = GoldenCase(
        "catalogs_photometry_rows__sdss_rows_match",
        request.node.callspec.id,
        tmp_path=tmp_path,
    )
    path = _sdss_fits(
        tmp_path / "sdss.fits", plates=[7167, 7167], mjds=[56604, 56604], fibers=[1, 2]
    )
    got = new.load_sdss_photometry_by_id(path, order)
    same(got, golden("line_36_14"))
    for ids in (order[::-1], []):
        same(new.take_sdss_rows(got, ids), golden("line_38_43"))
    golden.finish()


@pytest.mark.parametrize("order", [[SID_B, SID_A], [SID_A], []])
def test_desi_rows_and_take_match(tmp_path, order, request):
    golden = GoldenCase(
        "catalogs_photometry_rows__desi_rows_and_take_match",
        request.node.callspec.id,
        tmp_path=tmp_path,
    )
    optical = _opt_fits(
        tmp_path / "opt.fits",
        tid=[TID_A, TID_B, TID_A],
        ls=[LS_A, LS_B, LS_A],
        flux_g=[np.nan, -2.0, np.nan],
    )
    wise = _w12_fits(
        tmp_path / "wise.fits",
        tid=[TID_A, TID_B, TID_A],
        w1=[15.0, 0.0, np.nan],
        w1e=[0.1, -0.2, np.nan],
        w2=[np.nan, 14.0, 13.0],
        w2e=[np.nan, 0.3, 0.2],
    )
    for load, take, path in (
        ("load_desi_optical_by_id", "take_desi_optical_rows", optical),
        ("load_desi_bl_w12_by_id", "take_desi_w12_rows", wise),
    ):
        got = getattr(new, load)(path, order)
        same(got, golden("line_62_18"))
        for ids in (order[::-1], []):
            same(getattr(new, take)(got, ids), golden("line_64_47"))
    golden.finish()


def test_alignment_matches_and_errors():
    golden = GoldenCase("catalogs_photometry_rows__alignment_matches_and_errors", "")
    frame = pd.DataFrame(
        {
            "source_id": [SID_B, SID_A],
            "flux": [np.nan, -1.0],
            "identity": np.array([TID_B, TID_A], dtype=np.int64),
        }
    )
    for ids in ([SID_A, SID_B], [], [SID_A, SID_A], ["desi:1"]):
        a = outcome(new.align_frame_by_source_id, frame, ids)
        if isinstance(a, pd.DataFrame):
            same(a, golden("line_81_20"))
        else:
            same(a, golden("line_83_24"))
    for ids in (["desi:00011"], [SID_A, SID_A], ["invalid"]):
        same(outcome(new.wanted_source_ids, ids), golden("line_85_54"))
    golden.finish()


@pytest.mark.parametrize(
    "kind",
    ["wise_conflict", "optical_conflict", "missing", "survey", "duplicate_request"],
)
def test_reader_errors_match(tmp_path, kind, request):
    golden = GoldenCase(
        "catalogs_photometry_rows__reader_errors_match",
        request.node.callspec.id,
        tmp_path=tmp_path,
    )
    optical = _opt_fits(
        tmp_path / "opt.fits", tid=[TID_A, TID_A], ls=[LS_A, LS_A], flux_g=[1.0, 2.0]
    )
    wise = _w12_fits(
        tmp_path / "wise.fits",
        tid=[TID_A, TID_A],
        w1=[15.0, 15.1],
        w1e=[0.1, 0.1],
        w2=[14.0, 14.0],
        w2e=[0.2, 0.2],
    )
    load, path, ids = {
        "wise_conflict": ("load_desi_bl_w12_by_id", wise, [SID_A]),
        "optical_conflict": ("load_desi_optical_by_id", optical, [SID_A]),
        "missing": ("load_desi_optical_by_id", optical, [SID_B]),
        "survey": ("load_desi_optical_by_id", optical, [SDSS_A]),
        "duplicate_request": ("load_desi_bl_w12_by_id", wise, [SID_A, SID_A]),
    }[kind]
    same(outcome(getattr(new, load), path, ids), golden("line_113_53"))
    golden.finish()
