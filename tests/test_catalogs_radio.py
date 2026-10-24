"""FIRST/VLASS RQ masks: True means no counterpart."""

from __future__ import annotations

import numpy as np
import pytest
from astropy.table import Table

from qsokit.catalogs.radio import (
    apply_first_rq_filter,
    apply_vlass_rq_filter,
    clear_catalog_cache,
)

FIRST_MATCH_ARCSEC = 2.0
VLASS_MATCH_ARCSEC = 3.0
VLASS_SNR_MIN = 5.0


def _write_table(path, **cols):
    Table(cols).write(path, format="fits", overwrite=True)


def test_first_2arcsec_match(tmp_path):
    clear_catalog_cache()
    cat = tmp_path / "first.fits"
    _write_table(cat, RA=[180.0], DEC=[0.0])
    ra = np.array([180.0, 180.0 + 3.0 / 3600.0, 10.0])
    dec = np.array([0.0, 0.0, 0.0])
    rq = apply_first_rq_filter(
        ra, dec, catalog_path=cat, radius_arcsec=FIRST_MATCH_ARCSEC
    )
    np.testing.assert_array_equal(rq, [False, True, True])


def test_vlass_ignores_low_snr(tmp_path):
    clear_catalog_cache()
    cat = tmp_path / "vlass.fits"
    _write_table(
        cat,
        RA=[180.0, 181.0],
        DEC=[0.0, 0.0],
        SNR=[VLASS_SNR_MIN - 1.0, VLASS_SNR_MIN + 1.0],
    )
    ra = np.array([180.0, 181.0, 10.0])
    dec = np.zeros(3)
    rq = apply_vlass_rq_filter(
        ra,
        dec,
        catalog_path=cat,
        radius_arcsec=VLASS_MATCH_ARCSEC,
        snr_min=VLASS_SNR_MIN,
    )
    np.testing.assert_array_equal(rq, [True, False, True])


def test_missing_catalog_is_an_error(tmp_path):
    clear_catalog_cache()
    with pytest.raises(FileNotFoundError, match="radio catalog not found"):
        apply_first_rq_filter(
            [180.0],
            [0.0],
            catalog_path=tmp_path / "nope.fits",
            radius_arcsec=FIRST_MATCH_ARCSEC,
        )


def test_explicit_radius_and_snr_change_selection(tmp_path):
    cat = tmp_path / "custom.fits"
    _write_table(cat, RA=[180.0], DEC=[0.0], SNR=[6.0])
    clear_catalog_cache()
    args = ([180.0 + 2.5 / 3600], [0.0])
    assert apply_first_rq_filter(
        *args, catalog_path=cat, radius_arcsec=2.0
    ).tolist() == [True]
    assert apply_first_rq_filter(
        *args, catalog_path=cat, radius_arcsec=3.0
    ).tolist() == [False]
    clear_catalog_cache()
    assert apply_vlass_rq_filter(
        *args, catalog_path=cat, radius_arcsec=3.0, snr_min=7.0
    ).tolist() == [True]
    clear_catalog_cache()
    assert apply_vlass_rq_filter(
        *args, catalog_path=cat, radius_arcsec=3.0, snr_min=6.0
    ).tolist() == [False]
    clear_catalog_cache()


def test_cache_is_keyed_by_snr_cut(tmp_path):
    cat = tmp_path / "vlass.fits"
    _write_table(cat, RA=[180.0], DEC=[0.0], SNR=[6.0])
    clear_catalog_cache()
    args = ([180.0], [0.0])
    kw = {"catalog_path": cat, "radius_arcsec": 3.0}
    # No cache clearing between calls: each threshold must see its own cut.
    assert apply_vlass_rq_filter(*args, snr_min=7.0, **kw).tolist() == [True]
    assert apply_vlass_rq_filter(*args, snr_min=6.0, **kw).tolist() == [False]
    assert apply_vlass_rq_filter(*args, snr_min=7.0, **kw).tolist() == [True]
    # The FIRST reader of the same file applies no SNR cut.
    assert apply_first_rq_filter(*args, **kw).tolist() == [False]
    clear_catalog_cache()
