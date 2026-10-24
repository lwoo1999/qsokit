"""Frozen numerical contracts for golden_sample_photometry."""

from __future__ import annotations

import numpy as np
import pandas as pd

import qsokit.catalogs.photometry_rows as new_rows
import qsokit.sed.sample_photometry as new
import qsokit.table as new_table
from goldenutil import GoldenCase, call, same

sid = "sdss:7167-56604-12"


def _sdss(cls):
    return cls(
        source_id=np.asarray([sid], dtype=object),
        psfflux=np.array([[20.0, 30.0, 40.0, 35.0, 25.0]]),
        psfflux_ivar=np.full((1, 5), 100.0),
        extinction=np.array([[0.1, 0.08, 0.06, 0.05, 0.04]]),
        w1_flux=np.array([12.0]),
        w1_ivar=np.array([80.0]),
        w2_flux=np.array([9.0]),
        w2_ivar=np.array([70.0]),
        raw_multiplicity=np.array([1]),
    )


def _empty_opt(cls):
    return cls(
        source_id=np.asarray([], dtype=object),
        flux_g=np.asarray([], dtype=float),
        flux_r=np.asarray([], dtype=float),
        flux_z=np.asarray([], dtype=float),
        ivar_g=np.asarray([], dtype=float),
        ivar_r=np.asarray([], dtype=float),
        ivar_z=np.asarray([], dtype=float),
        ebv=np.asarray([], dtype=float),
        ls_id=np.asarray([], dtype=np.int64),
        raw_multiplicity=np.asarray([], dtype=int),
    )


def _empty_w12(cls):
    return cls(
        source_id=np.asarray([], dtype=object),
        w1=np.asarray([], dtype=float),
        w1_err=np.asarray([], dtype=float),
        w2=np.asarray([], dtype=float),
        w2_err=np.asarray([], dtype=float),
        raw_multiplicity=np.asarray([], dtype=int),
    )


def _parents(table):
    return table.SourceTable(
        pd.DataFrame({"source_id": [sid], "z": [1.05], "survey": ["sdss"]})
    )


def _allwise():
    return pd.DataFrame(
        {
            "source_id": [sid],
            "n_matches": [1],
            "w3flux": [4.0],
            "w3sigflux": [0.2],
            "w4flux": [2.5],
            "w4sigflux": [0.5],
            "ph_qual": ["AABB"],
            "cc_flags": ["0000"],
        }
    )


def test_build_sample_photometry_matches_golden():
    golden = GoldenCase("sample_photometry__build_sample_photometry_matches", "")
    got = new.build_sample_photometry(
        _parents(new_table),
        sdss=_sdss(new_rows.SdssRows),
        desi_opt=_empty_opt(new_rows.DesiOpticalRows),
        desi_w12=_empty_w12(new_rows.DesiW12Rows),
        allwise=_allwise(),
    )
    same(got, golden("line_97_14"))
    golden.finish()


def test_w34_choice_errors_match_golden():
    golden = GoldenCase("sample_photometry__w34_choice_errors_match", "")
    parents = _parents(new_table)
    kwargs = dict(
        sdss=_sdss(new_rows.SdssRows),
        desi_opt=_empty_opt(new_rows.DesiOpticalRows),
        desi_w12=_empty_w12(new_rows.DesiW12Rows),
    )
    same(call(new.build_sample_photometry, parents, **kwargs), golden("line_107_4"))
    golden.finish()
