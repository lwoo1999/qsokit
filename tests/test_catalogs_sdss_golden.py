"""Frozen numerical contracts for catalogs_sdss."""

import numpy as np
import pandas as pd
import pytest
from astropy.table import Table

from goldenutil import GoldenCase, call, same
from qsokit.catalogs import sdss as new
from test_catalogs_sdss import _write_sdss


@pytest.mark.parametrize("optional", [False, True])
def test_parent_matches(tmp_path, optional, request):
    golden = GoldenCase(
        "catalogs_sdss__parent_matches", request.node.callspec.id, tmp_path=tmp_path
    )
    lyke, ws = _write_sdss(tmp_path)
    if optional:
        table = Table.read(ws)
        table["LOGL3000"] = [45.0, np.nan, 44.0]
        table["LOGLEDD_RATIO"] = [-0.2, 0.0, np.nan]
        table.write(ws, overwrite=True)
    got = new.load_sdss_parent(lyke, ws).frame
    pd.testing.assert_frame_equal(got, golden("line_26_39"), check_exact=True)
    for name in got:
        a = got[name].to_numpy()
        same(a.dtype, golden("line_29_26"))
        if a.dtype.kind == "f":
            same(np.isnan(a), golden("line_31_47"))
            same(a, golden("line_32_37"))
        else:
            same(a, golden("line_34_37"))
    golden.finish()


@pytest.mark.parametrize("change", ["length", "PLATE", "MJD", "FIBERID"])
def test_identity_errors_match(tmp_path, change, request):
    golden = GoldenCase(
        "catalogs_sdss__identity_errors_match",
        request.node.callspec.id,
        tmp_path=tmp_path,
    )
    lyke, ws = _write_sdss(tmp_path)
    table = Table.read(ws)
    if change == "length":
        table = table[:-1]
    else:
        table[change][1] += 1
    table.write(ws, overwrite=True)
    same(call(new.load_sdss_parent, lyke, ws), golden("line_1_0"))
    golden.finish()
