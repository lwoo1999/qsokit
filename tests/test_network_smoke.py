"""The sole opt-in network test: three known SDSS quasars through example 01."""

import os
import runpy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from qsokit.catalogs.datalab import tap_csv

pytestmark = pytest.mark.skipif(
    os.environ.get("QSOKIT_NETWORK_TESTS") != "1",
    reason="real Data Lab requests require QSOKIT_NETWORK_TESTS=1",
)
ROOT = Path(__file__).resolve().parents[1]


def test_three_known_quasars_through_coordinate_example(tmp_path):
    # Keep the actual response for audit / offline replay, only under tmp_path.
    captured = tmp_path / "tap_response.csv"

    def tap(query, **kwargs):
        response = tap_csv(query, **kwargs)
        response.to_csv(captured, index=False)
        return response

    main = runpy.run_path(str(ROOT / "examples/01_sed_cf_from_coordinates.py"))["main"]
    result = main(
        [
            str(ROOT / "examples/data/sources.csv"),
            "--out-dir",
            str(tmp_path / "fit"),
            "--n-workers",
            "1",
        ],
        tap=tap,
    )
    sources = pd.read_csv(ROOT / "examples/data/sources.csv")
    expected_ids = ["ext:" + name for name in sources["name"]]
    assert result.source_id.tolist() == expected_ids
    matched = pd.read_parquet(tmp_path / "fit/ls_dr9_matches.parquet")
    assert matched.matched.tolist() == [True, True, True]
    assert result.success.tolist() == [True, True, True]
    assert np.isfinite(result[["log_cf", "log_l5100", "av_physical"]].to_numpy()).all()
    long = pd.read_csv(tmp_path / "fit/photometry_long.csv")
    assert "wise_w4" not in long.band.tolist()
    print(f"Recorded live TAP response: {captured}")
    print(f"Live pipeline output: {tmp_path / 'fit'}")
