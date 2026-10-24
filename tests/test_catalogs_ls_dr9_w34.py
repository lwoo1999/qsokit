"""LS DR9 identity, missingness, and region rules."""

import numpy as np
import pandas as pd
import pytest

from qsokit.catalogs.ls_dr9_w34 import (
    in_north_footprint,
    load_desi_ls_w12_by_id,
    pick_north,
    take_ls_w12_rows,
)
from qsokit.errors import AlignmentError, ContractError


def test_region_rule_filled_side_then_footprint():
    n_f = np.array([True, False, True, True, False])
    s_f = np.array([False, True, True, True, False])
    fp = np.array([False, True, True, False, True])
    assert pick_north(n_f, s_f, fp).tolist() == [True, False, True, False, False]


def test_north_footprint_dec_split_and_ngc():
    # NGC (b>0) above/below split; SGC above split stays south.
    got = in_north_footprint([180.0, 180.0, 10.0], [40.0, 30.0, 40.0])
    assert got.tolist() == [True, False, False]


def _files(tmp_path, map_rows, tab_rows):
    mp, tb = tmp_path / "map.parquet", tmp_path / "tab.parquet"
    pd.DataFrame(map_rows, columns=["targetid", "ls_id"]).to_parquet(mp)
    pd.DataFrame(
        tab_rows,
        columns=[
            "ls_id",
            "flux_w1",
            "flux_ivar_w1",
            "flux_w2",
            "flux_ivar_w2",
            "release",
        ],
    ).to_parquet(tb)
    return tb, mp


def test_loader_identity_and_order(tmp_path):
    tb, mp = _files(
        tmp_path,
        [(11, 101), (12, 102)],
        [(102, 2.0, 1.0, 3.0, 1.0, 9011), (101, 1.0, 1.0, 0.5, 0.0, 9010)],
    )
    r = load_desi_ls_w12_by_id(tb, mp, ["desi:12", "desi:11"])
    assert list(r.source_id) == ["desi:12", "desi:11"]
    assert list(r.flux_w1) == [2.0, 1.0]
    assert list(r.provenance["release"]) == [9011, 9010]
    assert list(take_ls_w12_rows(r, ["desi:11"]).ivar_w2) == [0.0]


def test_loader_missing_is_an_error_not_a_fallback(tmp_path):
    tb, mp = _files(tmp_path, [(11, 101)], [(101, 1.0, 1.0, 1.0, 1.0, 9010)])
    with pytest.raises(AlignmentError):
        load_desi_ls_w12_by_id(tb, mp, ["desi:99"])
    tb, mp = _files(tmp_path, [(11, 101), (12, 101)], [(101, 1.0, 1.0, 1.0, 1.0, 9010)])
    with pytest.raises(ContractError):
        load_desi_ls_w12_by_id(tb, mp, ["desi:11"])


def _sdss_ls_fits(tmp_path):
    from astropy.table import Table

    # Three DR16Q rows: south only; overlapping NGC above split; neither filled.
    d16 = tmp_path / "dr16q.fits"
    Table(
        {
            "PLATE": [1, 1, 2],
            "MJD": [5, 5, 6],
            "FIBERID": [1, 2, 3],
            "RA": [150.0, 180.0, 10.0],
            "DEC": [0.0, 50.0, 0.0],
        }
    ).write(d16)
    prov = (
        "nobs_w1",
        "nobs_w2",
        "rchisq_w1",
        "rchisq_w2",
        "wisemask_w1",
        "wisemask_w2",
        "mw_transmission_w1",
        "mw_transmission_w2",
    )
    out = {}
    for side, ra, f1 in (
        ("north", [0.0, 180.0, 0.0], [0.0, 7.0, 0.0]),
        ("south", [150.0, 180.0, 0.0], [3.0, 9.0, 0.0]),
    ):
        cols = {
            "RA": ra,
            "FLUX_W1": f1,
            "FLUX_IVAR_W1": [1.0, 1.0, 0.0],
            "FLUX_W2": [1.0, 2.0, 0.0],
            "FLUX_IVAR_W2": [4.0, 4.0, 0.0],
            "RELEASE": [9010, 9011, 0],
        }
        cols.update({p.upper(): [1.0, 1.0, 0.0] for p in prov})
        out[side] = tmp_path / f"{side}.fits"
        Table(cols).write(out[side])
    return d16, out["north"], out["south"]


def test_sdss_ls_w12_region_and_unfilled(tmp_path):
    from qsokit.catalogs.ls_dr9_w34 import load_sdss_ls_w12_by_id

    d16, n, s = _sdss_ls_fits(tmp_path)
    r = load_sdss_ls_w12_by_id(d16, n, s, ["sdss:2-6-3", "sdss:1-5-2", "sdss:1-5-1"])
    assert np.isnan(r.flux_w1[0]) and np.isnan(
        r.ivar_w1[0]
    )  # neither side filled -> NaN, no fallback
    assert (
        r.flux_w1[1] == 7.0 and r.provenance["use_north"][1] == 1.0
    )  # both filled, official rule -> north
    assert r.flux_w1[2] == 3.0 and r.provenance["use_north"][2] == 0.0  # south only
