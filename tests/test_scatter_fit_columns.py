"""Survey scatter-joins preserve source order and exact fitted column values."""

from __future__ import annotations

import numpy as np
import pandas as pd

from qsokit.table import FitTable, SourceTable, scatter_fit_columns

OII_PAIRS = (("sdss", "sdss_oii_nb2m"), ("desi", "desi_oii_nb2m"))
FIR_PAIRS = (("sdss", "sdss_fir_nb2m"), ("desi", "desi_fir_nb2m"))


def _legacy_scatter(sources, fits, pairs, columns, mask=None):
    """Pre-unification loop retained as a bitwise regression reference."""
    survey = np.asarray(sources.column("survey"))
    out = {col: np.full(len(sources), np.nan) for col in columns}
    for name, fit_id in pairs:
        use = survey == name
        if mask is not None:
            use = np.asarray(mask) & use
        if not use.any():
            continue
        sub = SourceTable(sources.frame.loc[use].reset_index(drop=True))
        joined = fits.join_onto(sub, fit_id=fit_id)
        for col in columns:
            out[col][use] = joined.column(col)
    return out


def _hand_tables():
    parent = SourceTable.from_records(
        [
            {
                "source_id": "sdss:1000-55000-1",
                "survey": "sdss",
                "z": 0.2,
                "log_mbh": 8.0,
            },
            {
                "source_id": "desi:10",
                "survey": "desi",
                "z": 0.3,
                "log_mbh": 8.1,
            },
            {
                "source_id": "sdss:1000-55000-2",
                "survey": "sdss",
                "z": 0.4,
                "log_mbh": 8.2,
            },
            {
                "source_id": "desi:11",
                "survey": "desi",
                "z": 0.5,
                "log_mbh": 8.3,
            },
        ]
    )
    fit_rows = [
        {
            "source_id": "desi:11",
            "fit_id": "desi_oii_nb2m",
            "log_cf": 0.25,
            "log_l5100_fit": 44.5,
        },
        {
            "source_id": "sdss:1000-55000-1",
            "fit_id": "sdss_oii_nb2m",
            "log_cf": 0.5,
            "log_l5100_fit": 44.0,
        },
        {
            "source_id": "sdss:1000-55000-1",
            "fit_id": "sdss_fir_nb2m",
            "log_cf": 1.5,
            "log_l5100_fit": 45.0,
        },
        {
            "source_id": "desi:10",
            "fit_id": "desi_oii_nb2m",
            "log_cf": 0.75,
            "log_l5100_fit": 44.25,
        },
        {
            "source_id": "desi:10",
            "fit_id": "desi_fir_nb2m",
            "log_cf": 1.75,
            "log_l5100_fit": 45.25,
        },
    ]
    fits = FitTable(pd.DataFrame(fit_rows).iloc[::-1].reset_index(drop=True))
    return parent, fits


def test_scatter_nan_for_mask_miss():
    parent, fits = _hand_tables()
    mask = np.array([True, False, True, True])
    got = scatter_fit_columns(
        parent, fits, OII_PAIRS, ("log_cf", "log_l5100_fit"), mask=mask
    )
    np.testing.assert_array_equal(got["log_cf"], np.array([0.5, np.nan, np.nan, 0.25]))
    np.testing.assert_array_equal(
        got["log_l5100_fit"], np.array([44.0, np.nan, np.nan, 44.5])
    )
    fir = scatter_fit_columns(parent, fits, FIR_PAIRS, ("log_cf",), mask=mask)
    np.testing.assert_array_equal(
        fir["log_cf"], np.array([1.5, np.nan, np.nan, np.nan])
    )
    closed = np.zeros(len(parent), dtype=bool)
    assert np.isnan(
        scatter_fit_columns(parent, fits, OII_PAIRS, ("log_cf",), mask=closed)["log_cf"]
    ).all()
    integer = np.array([1, 0, 1, 1])
    cast = scatter_fit_columns(parent, fits, OII_PAIRS, ("log_cf",), mask=integer)
    np.testing.assert_array_equal(cast["log_cf"], got["log_cf"])


def _shuffled_campaign(rng: np.random.Generator):
    rows = []
    fit_rows = []
    i = 0
    for survey, n, fit_oii, fit_fir in (
        ("sdss", 6, "sdss_oii_nb2m", "sdss_fir_nb2m"),
        ("desi", 6, "desi_oii_nb2m", "desi_fir_nb2m"),
    ):
        for k in range(n):
            if survey == "sdss":
                sid = f"sdss:{2000 + k}-55000-{10 + k}"
            else:
                sid = f"desi:{80000 + k}"
            rows.append(
                {
                    "source_id": sid,
                    "survey": survey,
                    "z": 0.2 + 0.05 * i,
                    "log_mbh": 7.4 + 0.11 * i,
                }
            )
            if k < n - 1:
                fit_rows.append(
                    {
                        "source_id": sid,
                        "fit_id": fit_oii,
                        "log_cf": -0.4 + 0.03 * i,
                        "log_l5100_fit": 44.0 + 0.02 * i,
                    }
                )
                fit_rows.append(
                    {
                        "source_id": sid,
                        "fit_id": fit_fir,
                        "log_cf": 0.8 + 0.04 * i,
                        "log_l5100_fit": 45.1 + 0.02 * i,
                    }
                )
            i += 1
    parent = SourceTable.from_records(rows).shuffled(rng)
    order = rng.permutation(len(fit_rows))
    fits = FitTable(pd.DataFrame(fit_rows).iloc[order].reset_index(drop=True))
    mask = np.ones(len(parent), dtype=bool)
    mask[int(rng.integers(0, len(parent)))] = False
    return parent, fits, mask


def test_scatter_matches_legacy_loop_after_shuffle():
    rng = np.random.default_rng(20261019)
    parent, fits, mask = _shuffled_campaign(rng)
    columns = ("log_cf", "log_l5100_fit")
    for pairs in (OII_PAIRS, FIR_PAIRS):
        for gate in (None, mask):
            got = scatter_fit_columns(parent, fits, pairs, columns, mask=gate)
            old = _legacy_scatter(parent, fits, pairs, columns, mask=gate)
            for col in columns:
                assert got[col].dtype == old[col].dtype
                np.testing.assert_array_equal(got[col], old[col])
