"""One tap(query) callable serves LS DR9 matching and W3/W4 neighbours."""

from __future__ import annotations

import numpy as np
import pandas as pd

from qsokit.catalogs.datalab import invoke_tap
from qsokit.catalogs.ls_dr9_tap import TRACTOR_COLUMNS, query_ls_dr9
from qsokit.wise.w34_neighbours import fetch_tile


def _ls_row() -> dict:
    row = {name: 0.0 for name in TRACTOR_COLUMNS}
    row["ls_id"] = 11
    row["ra"] = 10.0
    row["dec"] = 0.0
    row["type"] = "PSF"
    row["brick_primary"] = 1
    row["release"] = 9010
    return row


def test_invoke_tap_adds_first_column_only_when_declared():
    def with_column(query, *, first_column):
        return pd.DataFrame({"query": [query], "first_column": [first_column]})

    def plain(query):
        return pd.DataFrame({"query": [query]})

    framed = invoke_tap(with_column, "select 1")
    assert framed.loc[0, "first_column"] == "ls_id"
    assert list(invoke_tap(plain, "select 1").columns) == ["query"]
    star = invoke_tap(lambda *args, **kwargs: plain(args[0]), "select 1")
    assert list(star.columns) == ["query"]


def test_one_tap_function_serves_both_entry_points(tmp_path):
    seen: list[str] = []

    def tap(query: str) -> pd.DataFrame:
        seen.append(query)
        if "flux_g" in query:
            return pd.DataFrame([_ls_row()])
        return pd.DataFrame(
            {
                "ls_id": np.array([11], dtype=np.int64),
                "ra": [10.0],
                "dec": [0.0],
                "type": ["PSF"],
                "flux_w1": [8.0],
                "flux_ivar_w1": [100.0],
            }
        )

    sources = pd.DataFrame({"source_id": ["ext:q"], "ra": [10.0], "dec": [0.0]})
    matched = query_ls_dr9(sources, tap=tap)
    assert bool(matched.loc[0, "matched"])
    parents = sources
    rec = fetch_tile(tmp_path, "tile0009", 10.0, 0.0, parents, tap=tap)
    assert rec["status"] == "done"
    assert any("flux_g" in query for query in seen)
    assert any("flux_w1" in query and "flux_g" not in query for query in seen)
