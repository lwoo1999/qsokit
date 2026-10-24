"""SourceId joins and duplicate-fold contracts."""

import numpy as np
import pandas as pd
import pytest
from astropy.table import Table

from qsokit.catalogs.photometry_rows import (
    align_frame_by_source_id,
    load_desi_bl_w12_by_id,
    load_desi_optical_by_id,
    load_sdss_photometry_by_id,
    wanted_source_ids,
)
from qsokit.errors import AlignmentError, ContractError
from qsokit.ids import SourceId
from qsokit.table import SOURCE_ID_COL

TID_A = 2**53 + 1
TID_B = 2**53 + 2
LS_A = (np.int64(9010) << np.int64(40)) + np.int64(1)
LS_B = (np.int64(9010) << np.int64(40)) + np.int64(2)
SID_A = str(SourceId.desi(TID_A))
SID_B = str(SourceId.desi(TID_B))
SDSS_A = str(SourceId.sdss(7167, 56604, 1))
SDSS_B = str(SourceId.sdss(7167, 56604, 2))


def _write_fits(path, **cols):
    Table(cols).write(path, overwrite=True)
    return path


def _sdss_fits(path, *, plates, mjds, fibers, duplicate=False):
    n = len(plates)
    flux = np.ones((n, 5), dtype=float) * 10.0
    ivar = np.ones((n, 5), dtype=float)
    ext = np.zeros((n, 5), dtype=float)
    w1 = np.full(n, 100.0)
    w1i = np.ones(n)
    w2 = np.full(n, 80.0)
    w2i = np.ones(n)
    if duplicate:
        plates = list(plates) + [plates[0]]
        mjds = list(mjds) + [mjds[0]]
        fibers = list(fibers) + [fibers[0]]
        flux = np.vstack([flux, flux[:1]])
        ivar = np.vstack([ivar, ivar[:1]])
        ext = np.vstack([ext, ext[:1]])
        w1 = np.append(w1, w1[0])
        w1i = np.append(w1i, w1i[0])
        w2 = np.append(w2, w2[0])
        w2i = np.append(w2i, w2i[0])
    return _write_fits(
        path,
        PLATE=np.asarray(plates, dtype=np.int32),
        MJD=np.asarray(mjds, dtype=np.int32),
        FIBERID=np.asarray(fibers, dtype=np.int32),
        PSFFLUX=flux,
        PSFFLUX_IVAR=ivar,
        EXTINCTION=ext,
        W1_FLUX=w1,
        W1_FLUX_IVAR=w1i,
        W2_FLUX=w2,
        W2_FLUX_IVAR=w2i,
    )


def _opt_fits(path, *, tid, ls, flux_g, extra_rows=None):
    tid = np.asarray(tid, dtype=np.int64)
    ls = np.asarray(ls, dtype=np.int64)
    n = len(tid)
    cols = {
        "TARGETID": tid,
        "LS_ID": ls,
        "EBV": np.zeros(n),
        "FLUX_g": np.asarray(flux_g, dtype=float),
        "FLUX_r": np.ones(n),
        "FLUX_z": np.ones(n),
        "FLUX_IVAR_g": np.ones(n),
        "FLUX_IVAR_r": np.ones(n),
        "FLUX_IVAR_z": np.ones(n),
    }
    if extra_rows:
        for key, val in extra_rows.items():
            cols[key] = np.concatenate([cols[key], np.asarray(val)])
    return _write_fits(path, **cols)


def _w12_fits(path, *, tid, w1, w1e, w2, w2e):
    return _write_fits(
        path,
        TARGETID=np.asarray(tid, dtype=np.int64),
        W1mag=np.asarray(w1, dtype=float),
        e_W1mag=np.asarray(w1e, dtype=float),
        W2mag=np.asarray(w2, dtype=float),
        e_W2mag=np.asarray(w2e, dtype=float),
    )


def test_duplicate_requested_source_id_refused():
    with pytest.raises(ContractError, match="duplicate source_id"):
        wanted_source_ids([SID_A, SID_A])


def test_unordered_join_and_missing_source_id():
    frame = pd.DataFrame({SOURCE_ID_COL: [SID_B, SID_A], "val": [2.0, 1.0]})
    out = align_frame_by_source_id(frame, [SID_A, SID_B])
    assert list(out[SOURCE_ID_COL]) == [SID_A, SID_B]
    assert list(out["val"]) == [1.0, 2.0]
    with pytest.raises(AlignmentError, match="missing"):
        align_frame_by_source_id(frame, [SID_A, str(SourceId.desi(3))])
    with pytest.raises(ContractError, match="duplicate source_id"):
        align_frame_by_source_id(
            pd.concat([frame, frame.iloc[[0]]], ignore_index=True),
            [SID_A, SID_B],
        )


def test_adjacent_ids_above_2p53_not_merged(tmp_path):
    assert TID_A != int(np.float64(TID_A))
    opt = _opt_fits(
        tmp_path / "opt.fits",
        tid=[TID_B, TID_A],
        ls=[LS_B, LS_A],
        flux_g=[20.0, 10.0],
    )
    rows = load_desi_optical_by_id(opt, [SID_A, SID_B])
    assert rows.ls_id.dtype == np.int64
    assert int(rows.ls_id[0]) == int(LS_A)
    assert int(rows.ls_id[1]) == int(LS_B)
    assert int(rows.ls_id[0]) != int(np.float64(LS_A))
    assert float(rows.flux_g[0]) == 10.0
    assert float(rows.flux_g[1]) == 20.0
    w12 = load_desi_bl_w12_by_id(
        _w12_fits(
            tmp_path / "w12.fits",
            tid=[TID_B, TID_A],
            w1=[15.1, 15.0],
            w1e=[0.2, 0.1],
            w2=[14.1, 14.0],
            w2e=[0.2, 0.1],
        ),
        [SID_A, SID_B],
    )
    assert list(w12.source_id) == [SID_A, SID_B]
    assert w12.w1[0] == 15.0
    assert w12.w1[1] == 15.1


def test_desi_optical_fold_and_conflicts(tmp_path):
    opt = _opt_fits(
        tmp_path / "opt.fits",
        tid=[TID_A, TID_A, TID_B],
        ls=[LS_A, LS_A, LS_B],
        flux_g=[10.0, 10.0, 20.0],
    )
    rows = load_desi_optical_by_id(opt, [SID_B, SID_A])
    assert list(rows.source_id) == [SID_B, SID_A]
    assert int(rows.raw_multiplicity[0]) == 1
    assert int(rows.raw_multiplicity[1]) == 2
    assert float(rows.flux_g[1]) == 10.0
    bad = _opt_fits(
        tmp_path / "bad.fits",
        tid=[TID_A, TID_A],
        ls=[LS_A, LS_B],
        flux_g=[10.0, 10.0],
    )
    with pytest.raises(ContractError, match="conflicting DESI optical LS_ID"):
        load_desi_optical_by_id(bad, [SID_A])
    flux_bad = _opt_fits(
        tmp_path / "flux_bad.fits",
        tid=[TID_A, TID_A],
        ls=[LS_A, LS_A],
        flux_g=[10.0, 11.0],
    )
    with pytest.raises(ContractError, match="conflicting DESI optical flux_g"):
        load_desi_optical_by_id(flux_bad, [SID_A])


def test_wise_unique_pair_nan_complement_and_true_conflict(tmp_path):
    good = _w12_fits(
        tmp_path / "good.fits",
        tid=[TID_A, TID_A],
        w1=[15.0, np.nan],
        w1e=[0.1, np.nan],
        w2=[np.nan, 14.0],
        w2e=[np.nan, 0.2],
    )
    rows = load_desi_bl_w12_by_id(good, [SID_A])
    assert rows.raw_multiplicity[0] == 2
    assert rows.w1[0] == 15.0 and rows.w1_err[0] == 0.1
    assert rows.w2[0] == 14.0 and rows.w2_err[0] == 0.2
    stitch = _w12_fits(
        tmp_path / "stitch.fits",
        tid=[TID_A, TID_A],
        w1=[15.0, np.nan],
        w1e=[np.nan, 0.3],
        w2=[np.nan, np.nan],
        w2e=[np.nan, np.nan],
    )
    missing = load_desi_bl_w12_by_id(stitch, [SID_A])
    assert np.isnan(missing.w1[0]) and np.isnan(missing.w1_err[0])
    conflict = _w12_fits(
        tmp_path / "conflict.fits",
        tid=[TID_A, TID_A],
        w1=[15.0, 15.5],
        w1e=[0.1, 0.2],
        w2=[14.0, np.nan],
        w2e=[0.1, np.nan],
    )
    with pytest.raises(ContractError, match="conflicting DESI BL W1"):
        load_desi_bl_w12_by_id(conflict, [SID_A])


def test_sdss_catalog_duplicate_and_missing(tmp_path):
    path = _sdss_fits(
        tmp_path / "lyke.fits",
        plates=[7167, 7167],
        mjds=[56604, 56604],
        fibers=[1, 2],
    )
    rows = load_sdss_photometry_by_id(path, [SDSS_B, SDSS_A])
    assert list(rows.source_id) == [SDSS_B, SDSS_A]
    with pytest.raises(AlignmentError, match="missing"):
        load_sdss_photometry_by_id(path, [str(SourceId.sdss(7167, 56604, 9))])
    dup = _sdss_fits(
        tmp_path / "dup.fits",
        plates=[7167],
        mjds=[56604],
        fibers=[1],
        duplicate=True,
    )
    with pytest.raises(ContractError, match="duplicate source_id"):
        load_sdss_photometry_by_id(dup, [SDSS_A])
