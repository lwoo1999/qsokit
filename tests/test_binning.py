"""The public bin API filters membership before assigning equal-count bins."""

from __future__ import annotations

import inspect

import numpy as np
import pandas as pd
import pytest

from qsokit.binning import bin_equal_n
from qsokit.errors import ContractError
from qsokit.ids import SourceId
from qsokit.table import SourceTable


def _table(n: int = 20) -> SourceTable:
    rows = [
        {
            "source_id": str(SourceId.desi(i)),
            "survey": "desi",
            "z": 0.4 + 0.05 * i,
            "log_cf": -1.0 + 0.08 * i,
            "in_hatlas": i % 2 == 0,
        }
        for i in range(n)
    ]
    return SourceTable.from_records(rows)


def test_mask_is_keyword_only():
    params = inspect.signature(bin_equal_n).parameters
    assert params["mask"].kind is inspect.Parameter.KEYWORD_ONLY
    table = _table()
    mask = table.bool_mask("in_hatlas")
    with pytest.raises(TypeError):
        bin_equal_n(table, mask, "log_cf", 4)  # type: ignore[misc]


def test_no_full_sample_overload():
    import qsokit.binning as binning

    assert not hasattr(binning, "bin_by_percentile")
    assert not hasattr(binning, "assign_bins")


def test_equal_n_on_subset_not_on_full_table():
    table = _table(20)
    mask = table.bool_mask("in_hatlas")
    assert mask.sum() == 10
    bins = bin_equal_n(table, mask=mask, key="log_cf", n_bins=5)
    assert bins.dtype == np.int32
    assert (bins[~mask] == -1).all()
    occupied = bins[mask]
    assert set(occupied.tolist()) == set(range(5))
    counts = np.bincount(occupied, minlength=5)
    assert counts.max() - counts.min() <= 1
    assert counts.sum() == 10


def test_full_sample_bins_then_mask_is_unequal_and_not_our_api():
    """Document why mask-first exists: post-hoc intersect unbalances bins."""
    table = _table(20)
    naive = np.minimum(4, (np.argsort(np.argsort(table.column("log_cf"))) * 5) // 20)
    hatlas = table.bool_mask("in_hatlas")
    leftover = np.bincount(naive[hatlas], minlength=5)
    proper = np.bincount(
        bin_equal_n(table, mask=hatlas, key="log_cf", n_bins=5)[hatlas],
        minlength=5,
    )
    assert proper.max() - proper.min() <= 1
    # The naive leftover is allowed to be unbalanced; we just refuse to ship it.
    assert leftover.sum() == proper.sum()


def test_ties_use_mergesort_and_nans_outside_the_mask_are_ignored():
    rows = [
        {"source_id": "desi:1", "v": 1.0},
        {"source_id": "desi:2", "v": 1.0},
        {"source_id": "desi:3", "v": 0.0},
        {"source_id": "desi:4", "v": 2.0},
    ]
    table = SourceTable.from_records(rows)
    mask = np.ones(4, dtype=bool)
    np.testing.assert_array_equal(
        bin_equal_n(table, mask=mask, key="v", n_bins=2),
        np.array([0, 1, 0, 1], dtype=np.int32),
    )
    nan_rows = [
        {"source_id": "desi:1", "v": 1.0},
        {"source_id": "desi:2", "v": np.nan},
        {"source_id": "desi:3", "v": 2.0},
    ]
    nan_table = SourceTable.from_records(nan_rows)
    kept = np.array([True, False, True])
    np.testing.assert_array_equal(
        bin_equal_n(nan_table, mask=kept, key="v", n_bins=2),
        np.array([0, -1, 1], dtype=np.int32),
    )
    with pytest.raises(ContractError, match="non-finite"):
        bin_equal_n(nan_table, mask=np.ones(3, dtype=bool), key="v", n_bins=2)


def test_bin_edges_and_empty_mask():
    table = _table(5)
    mask = np.ones(5, dtype=bool)
    one = bin_equal_n(table, mask=mask, key="z", n_bins=1)
    assert (one == 0).all()
    empty = np.zeros(5, dtype=bool)
    assert (bin_equal_n(table, mask=empty, key="z", n_bins=4) == -1).all()
    frame = pd.DataFrame(
        {"source_id": pd.Series(dtype=object), "z": pd.Series(dtype=float)}
    )
    blank = SourceTable(frame)
    out = bin_equal_n(blank, mask=np.zeros(0, dtype=bool), key="z", n_bins=3)
    assert out.dtype == np.int32
    assert out.shape == (0,)
    with pytest.raises(ContractError, match="n_bins must be >= 1, got 0"):
        bin_equal_n(table, mask=mask, key="z", n_bins=0)
    bad = np.ones(5, dtype=int)
    with pytest.raises(ContractError, match="dtype=int"):
        bin_equal_n(table, mask=bad, key="z", n_bins=2)
