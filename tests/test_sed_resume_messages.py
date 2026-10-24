"""Resume errors name the contract field or the changed photometry."""

from __future__ import annotations

import json

import pandas as pd
import pytest

from qsokit.errors import ContractError
from qsokit.sed.linear import BandMeasurement, SourcePhotometry
from qsokit.sed.parallel_fit import chunk_paths, load_completed_chunk
from qsokit.sed.resume_hash import (
    build_sed_model_contract,
    reuse_or_refuse_model_contract,
)


def _phot() -> SourcePhotometry:
    return SourcePhotometry(
        source_id="ext:resume",
        z=0.5,
        bands=(
            BandMeasurement(
                band="sdss_g",
                fnu_jy=0.2,
                sigma_stat_jy=0.05,
                cal_version="test",
                source="test",
            ),
        ),
    )


def test_contract_refusal_names_cosmology_and_include_cal(tmp_path):
    path = tmp_path / "model_contract.json"
    base = build_sed_model_contract(include_cal=True)
    left = dict(base)
    left["fit_sources"] = {
        "version": 1,
        "cosmology": {"class": "Planck15"},
        "upper_limits": [],
    }
    reuse_or_refuse_model_contract(path, left)
    saved = path.read_bytes()
    right = dict(base)
    right["fit_sources"] = {
        "version": 1,
        "cosmology": {"class": "Planck18"},
        "upper_limits": [],
    }
    with pytest.raises(ContractError, match="cosmology") as raised:
        reuse_or_refuse_model_contract(path, right)
    message = str(raised.value)
    assert "refusing resume" in message
    assert path.read_bytes() == saved

    other = tmp_path / "cal.json"
    reuse_or_refuse_model_contract(other, build_sed_model_contract(include_cal=True))
    changed = build_sed_model_contract(include_cal=False)
    with pytest.raises(ContractError, match="include_cal") as raised_cal:
        reuse_or_refuse_model_contract(other, changed)
    assert "refusing resume" in str(raised_cal.value)


def test_input_hash_mismatch_names_photometry(tmp_path):
    phot = _phot()
    contract = build_sed_model_contract(include_cal=True)
    paths = chunk_paths(tmp_path, 0)
    pd.DataFrame({"source_id": [phot.source_id]}).to_parquet(paths["parquet"])
    paths["json"].write_text(
        json.dumps(
            {
                "status": "COMPLETED",
                "source_ids": [phot.source_id],
                "input_hash": "0" * 64,
            }
        )
    )
    with pytest.raises(ContractError, match="photometry or source table") as raised:
        load_completed_chunk(
            [phot],
            chunk_dir=tmp_path,
            index=0,
            include_cal=True,
            model_contract=contract,
        )
    message = str(raised.value)
    assert "input_hash mismatch" in message
    assert "refusing stale chunk" in message
