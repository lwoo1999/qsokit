"""Frozen numerical contracts for catalogs_ls_dr9_w34."""

import numpy as np
import pandas as pd
import pytest
from astropy.table import Table

from _catalog_equivalence import outcome
from goldenutil import GoldenCase, same
from qsokit.catalogs import ls_dr9_w34 as new
from test_catalogs_ls_dr9_w34 import _sdss_ls_fits


def _all_files(tmp_path):
    d16, north, south = _sdss_ls_fits(tmp_path)
    for path in (north, south):
        table = Table.read(path)
        table["FLUX_W3"] = [-2.0, 3.0, 0.0]
        table["FLUX_IVAR_W3"] = [0.25, np.nan, 0.0]
        table["FLUX_W4"] = [5.0, np.nan, 0.0]
        table["FLUX_IVAR_W4"] = [0.0, 4.0, 0.0]
        for name in new.PROVENANCE_COLS:
            if name.upper() not in table.colnames:
                table[name.upper()] = [1.0, 2.0, 0.0]
        table.write(path, overwrite=True)
    mapping = tmp_path / "mapping.parquet"
    tractor = tmp_path / "tractor.parquet"
    tid = [2**53 + 1, 2**53 + 2]
    ls_id = [2**54 + 1, 2**54 + 2]
    pd.DataFrame({"targetid": tid, "ls_id": ls_id}).to_parquet(mapping)
    columns = {
        "ls_id": ls_id[::-1],
        "flux_w1": [-1.0, 2.0],
        "flux_ivar_w1": [0.0, 1.0],
        "flux_w2": [np.nan, 3.0],
        "flux_ivar_w2": [2.0, np.nan],
        "flux_w3": [-2.0, 4.0],
        "flux_ivar_w3": [1.0, 0.0],
        "flux_w4": [np.nan, 5.0],
        "flux_ivar_w4": [np.nan, -1.0],
    }
    for name in (*new.PROVENANCE_COLS, *new.W12_PROVENANCE_COLS):
        columns[name] = [1.0, np.nan]
    pd.DataFrame(columns).to_parquet(tractor)
    return {
        "dr16q": d16,
        "sdss_north": north,
        "sdss_south": south,
        "desi_parquet": tractor,
        "desi_parent_map": mapping,
    }


@pytest.mark.parametrize("bands", ["w12", "w34"])
def test_survey_readers_match(tmp_path, bands, request):
    golden = GoldenCase(
        "catalogs_ls_dr9_w34__survey_readers_match",
        request.node.callspec.id,
        tmp_path=tmp_path,
    )
    paths = _all_files(tmp_path)
    for survey, args, ids in (
        (
            "sdss",
            [paths["dr16q"], paths["sdss_north"], paths["sdss_south"]],
            ["sdss:2-6-3", "sdss:1-5-2", "sdss:1-5-1"],
        ),
        (
            "desi",
            [paths["desi_parquet"], paths["desi_parent_map"]],
            [f"desi:{2**53 + 1}", f"desi:{2**53 + 2}"],
        ),
    ):
        name = f"load_{survey}_ls_{bands}_by_id"
        for wanted in (ids, ids[::-1], []):
            got = getattr(new, name)(*args, wanted)
            same(got, golden("line_77_22"))
            for subset in (wanted[::-1], []):
                same(
                    getattr(new, f"take_ls_{bands}_rows")(got, subset),
                    golden("line_81_20"),
                )
    golden.finish()


def test_mixed_survey_matches(tmp_path):
    golden = GoldenCase(
        "catalogs_ls_dr9_w34__mixed_survey_matches", "", tmp_path=tmp_path
    )
    paths = _all_files(tmp_path)
    for ids in (
        [f"desi:{2**53 + 2}", "sdss:2-6-3", f"desi:{2**53 + 1}", "sdss:1-5-2"],
        [],
        ["sdss:1-5-1"],
    ):
        same(new.load_ls_w34_by_id(paths, ids), golden("line_92_48"))
    golden.finish()


def test_region_rule_matches():
    golden = GoldenCase("catalogs_ls_dr9_w34__region_rule_matches", "")
    ra = [180.0, 180.0, 10.0, 180.0]
    dec = [32.375, np.nextafter(32.375, 0), 40.0, 70.0]
    same(new.in_north_footprint(ra, dec), golden("line_98_42"))
    same(new.sdss_row_key([1, 2], [5, 6], [3, 4]), golden("line_101_8"))
    a, b, c = np.meshgrid([False, True], [False, True], [False, True])
    same(new.pick_north(a, b, c), golden("line_104_34"))
    golden.finish()


@pytest.mark.parametrize(
    "problem",
    [
        "missing_id",
        "duplicate_map_target",
        "duplicate_map_ls",
        "duplicate_tractor",
        "missing_column",
        "wrong_survey",
        "duplicate_request",
    ],
)
def test_parquet_errors_match(tmp_path, problem, request):
    golden = GoldenCase(
        "catalogs_ls_dr9_w34__parquet_errors_match",
        request.node.callspec.id,
        tmp_path=tmp_path,
    )
    paths = _all_files(tmp_path)
    mp = paths["desi_parent_map"]
    tb = paths["desi_parquet"]
    wanted = [f"desi:{2**53 + 1}"]
    if problem.startswith("duplicate_map"):
        frame = pd.read_parquet(mp)
        column = "targetid" if problem.endswith("target") else "ls_id"
        frame.loc[1, column] = frame.loc[0, column]
        frame.to_parquet(mp)
    elif problem == "duplicate_tractor":
        frame = pd.read_parquet(tb)
        frame.loc[1, "ls_id"] = frame.loc[0, "ls_id"]
        frame.to_parquet(tb)
    elif problem == "missing_column":
        pd.read_parquet(tb).drop(columns="flux_w3").to_parquet(tb)
    elif problem == "wrong_survey":
        wanted = ["sdss:1-5-1"]
    elif problem == "duplicate_request":
        wanted *= 2
    else:
        wanted = ["desi:1"]
    same(outcome(new.load_desi_ls_w34_by_id, tb, mp, wanted), golden("line_140_66"))
    golden.finish()


def test_explicit_config_matches(tmp_path, monkeypatch):
    golden = GoldenCase(
        "catalogs_ls_dr9_w34__explicit_config_matches", "", tmp_path=tmp_path
    )
    paths = _all_files(tmp_path)
    cfg = {"ls_dr9": {k: str(v) for k, v in paths.items()}}
    same(new.ls_w34_paths_from_config(data_paths=cfg), golden("line_150_56"))
    cfg["ls_dr9"]["desi_parquet"] = str(tmp_path / "missing")
    same(outcome(new.ls_w34_paths_from_config, data_paths=cfg), golden("line_153_68"))
    golden.finish()
