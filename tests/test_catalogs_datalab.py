"""Frozen numerical contracts for catalogs_datalab."""

from __future__ import annotations

import io

import numpy as np
import pandas as pd
import pytest

from goldenutil import GoldenCase, same
from qsokit.catalogs import datalab

CSV = "ls_id,ra,dec,type,flux_w1,flux_ivar_w1\n1,10.0,-1.0,PSF,5.0,2.0\n"


def test_box_wraps_through_ra_zero():
    clause = datalab.box_clause(0.0001, 0.0, 0.01)
    assert "ra BETWEEN 359." in clause and "ra BETWEEN 0 AND" in clause


def test_tap_csv_retries_error_pages(monkeypatch):
    pages = iter(["<html>busy</html>", CSV])
    monkeypatch.setattr(datalab.time, "sleep", lambda s: None)
    monkeypatch.setattr(
        datalab.urllib.request,
        "urlopen",
        lambda req, timeout: io.BytesIO(next(pages).encode()),
    )
    got = datalab.tap_csv("SELECT ls_id FROM ls_dr9.tractor")
    pd.testing.assert_frame_equal(got, pd.read_csv(io.StringIO(CSV)))


def test_tap_csv_raises_last_error(monkeypatch):
    monkeypatch.setattr(datalab.time, "sleep", lambda s: None)
    monkeypatch.setattr(
        datalab.urllib.request,
        "urlopen",
        lambda req, timeout: io.BytesIO(b"<html>down</html>"),
    )
    with pytest.raises(RuntimeError, match="down"):
        datalab.tap_csv("SELECT 1", retries=2)


def test_golden_clauses_and_query():
    golden = GoldenCase("catalogs_datalab__clauses_and_query", "")
    rng = np.random.default_rng(0)
    for ra, dec, half in zip(
        rng.uniform(-5, 365, 200),
        rng.uniform(-89, 89, 200),
        rng.uniform(0, 2, 200),
        strict=True,
    ):
        same(datalab.box_clause(ra, dec, half), golden("line_55_52"))
        same(datalab.ra_clauses(ra - half, ra + half), golden("line_56_59"))
    same(datalab.TAP, golden("line_59_26"))
    same(datalab.TIMEOUT_S, golden("line_60_32"))
    same(datalab.RETRIES, golden("line_61_30"))
    golden.finish()
