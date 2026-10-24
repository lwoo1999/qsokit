"""Frozen numerical contracts for censoring_threshold."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from goldenutil import GoldenCase
from qsokit.errors import ContractError
from qsokit.sed.censoring import threshold_censor


def _rows():
    rng = np.random.default_rng(1)
    n = 50
    return pd.DataFrame(
        {
            "source_id": [f"desi:{i}" for i in range(n)],
            "band": "wise_w3",
            "fnu_jy": rng.normal(0, 0.001, n),
            "sigma_stat_jy": rng.uniform(0.0001, 0.0005, n),
            "kind": rng.choice(["gaussian", "upper_limit", "blend_upper"], n),
            "limit_nsigma": np.where(rng.random(n) < 0.5, 3.0, np.nan),
        }
    )


def test_threshold_rules():
    out = threshold_censor(_rows(), 3.0)
    snr = out.fnu_jy / out.sigma_stat_jy
    cens = out.kind != "blend_upper"
    assert (out.kind[cens & (snr >= 3)] == "gaussian").all()
    assert (out.kind[cens & (snr < 3)] == "upper_limit").all()
    assert (out.limit_nsigma[out.kind == "upper_limit"] == 3.0).all()


def test_refuses_bad_threshold():
    with pytest.raises(ContractError):
        threshold_censor(_rows(), 0.0)


def test_golden_threshold_censor():
    golden = GoldenCase("censoring_threshold__threshold_censor", "")
    for nsigma in (3.0, 5.0):
        pd.testing.assert_frame_equal(
            threshold_censor(_rows(), nsigma), golden("line_48_47"), check_exact=True
        )
    golden.finish()
