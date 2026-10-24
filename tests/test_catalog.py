"""Catalog readers preserve columns; sky matches preserve source identity."""

from __future__ import annotations

import numpy as np
import pytest
from astropy.table import Table

from qsokit.catalogs.io import as_array, col, open_table
from qsokit.catalogs.match import match_source_ids
from qsokit.errors import ContractError


def test_sky_match_assigns_ids():
    cat_ids = np.array(["sdss:1-1-1", "sdss:1-1-2"])
    ids, ok = match_source_ids(
        [180.0],
        [0.0],
        [180.0, 181.0],
        [0.0, 0.0],
        cat_ids,
        radius_arcsec=1.0,
    )
    assert ids[0] == "sdss:1-1-1"
    assert ok[0]


def test_sky_match_rejects_misses():
    with pytest.raises(ContractError, match="unmatched"):
        match_source_ids(
            [10.0],
            [20.0],
            [180.0],
            [0.0],
            ["sdss:1-1-1"],
            radius_arcsec=0.05,
        )


def test_sky_match_follows_source_order_and_requires_the_keyword():
    ids, ok = match_source_ids(
        [181.0, 180.0],
        [0.0, 0.0],
        [180.0, 181.0],
        [0.0, 0.0],
        ["desi:1", "desi:2"],
        radius_arcsec=1.0,
    )
    assert ids.dtype == object
    assert list(ids) == ["desi:2", "desi:1"]
    assert ok.dtype == bool
    assert ok.all()
    with pytest.raises(TypeError):
        match_source_ids([0.0], [0.0], [0.0], [0.0], ["desi:1"], 1.0)  # type: ignore[misc]
    with pytest.raises(ContractError, match="1/2"):
        match_source_ids(
            [0.0, 10.0],
            [0.0, 0.0],
            [0.0],
            [0.0],
            ["desi:1"],
            radius_arcsec=1.0,
        )


def test_col_is_case_insensitive_and_names_the_miss():
    table = Table()
    table["Ra"] = [1.5, 2.5]
    np.testing.assert_array_equal(col(table, "RA"), [1.5, 2.5])
    np.testing.assert_array_equal(as_array(table, "ra"), np.array([1.5, 2.5]))
    assert as_array(table, "ra").dtype == np.float64
    with pytest.raises(ContractError) as exc:
        col(table, "DEC", "dec")
    assert str(exc.value) == "missing column ('DEC', 'dec'); have ['Ra']"


def test_open_table_memmaps_fits_and_falls_back_for_csv(tmp_path):
    table = Table()
    table["RA"] = [180.0, 181.0]
    table["DEC"] = [0.0, 1.0]
    table["ID"] = np.array([11, 22], dtype=np.int64)
    fits_path = tmp_path / "cat.fits"
    table.write(fits_path, overwrite=True)
    data, hdul = open_table(fits_path)
    try:
        assert hdul is not None
        np.testing.assert_array_equal(as_array(data, "ra"), [180.0, 181.0])
        np.testing.assert_array_equal(as_array(data, "dec"), [0.0, 1.0])
        np.testing.assert_array_equal(
            as_array(data, "id", dtype=np.int64), np.array([11, 22])
        )
    finally:
        hdul.close()
    csv_path = tmp_path / "cat.csv"
    table.write(csv_path, format="csv", overwrite=True)
    rec, handle = open_table(csv_path)
    assert handle is None
    np.testing.assert_array_equal(as_array(rec, "RA"), [180.0, 181.0])


def test_open_table_does_not_hide_a_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        open_table(tmp_path / "missing.fits")
