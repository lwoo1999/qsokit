"""Frozen numerical contracts for golden_resume_hash."""

from __future__ import annotations

from pathlib import Path

import numpy as np

import qsokit.catalogs.ls_dr9_w34 as ls_mod
import qsokit.catalogs.photometry_rows as rows_mod
import qsokit.constants as constants_mod
import qsokit.hashing as hashing
import qsokit.sed.hc as hc_mod
import qsokit.sed.linear as linear_mod
import qsokit.sed.linear_fit as linear_fit_mod
import qsokit.sed.models as models_mod
import qsokit.sed.photon as photon_mod
import qsokit.sed.resume_hash as new
import qsokit.sed.sample_photometry as sample_mod
from goldenutil import GoldenCase, call, same

_PUBLIC = (
    "reuse_or_refuse_model_contract",
    "num_token",
    "build_sed_model_contract",
    "source_photometry_payload",
    "sed_chunk_input_hash",
    "verify_result_hash",
    "build_photometry_input_contract",
    "build_photometry_ls_input_contract",
    "photometry_chunk_input_hash",
    "admit_prior_contract",
)
_MODEL_CODE = {
    "sed/hc.py": hc_mod,
    "sed/models.py": models_mod,
    "sed/linear_fit.py": linear_fit_mod,
    "sed/photon.py": photon_mod,
    "constants.py": constants_mod,
}
_SCALAR_KEYS = (
    "kind",
    "photometry_cal_version",
    "error_policy",
    "n_param",
    "include_cal",
    "bounds_lb",
    "bounds_ub",
    "initial_params",
    "temp_starts",
    "templates",
    "rsr_packaged",
    "rsr_data",
)


def _code(mod) -> str:
    return hashing.file_sha256(Path(mod.__file__).resolve())


def test_model_contract_assets_match_golden_and_code_is_qsokit():
    golden = GoldenCase(
        "resume_hash__model_contract_assets_match_and_code_is_qsokit", ""
    )
    got = new.build_sed_model_contract(include_cal=True)
    for key in _SCALAR_KEYS:
        same(got[key], golden("line_82_23"))
    same(list(got["code_files"]), golden("line_83_38"))
    assert set(got["code_files"]) == set(_MODEL_CODE)
    for key, mod in _MODEL_CODE.items():
        assert got["code_files"][key] == _code(mod)
        assert got["code_files"][key] != golden("line_87_41")
    other = new.build_sed_model_contract(include_cal=False)
    assert hashing.sha256_obj(got) != hashing.sha256_obj(other)
    assert "data/rsr/decam/i" not in got["rsr_data"]
    assert not any(key.startswith("data/rsr/ukidss") for key in got["rsr_data"])
    golden.finish()


def test_num_token_and_chunk_hashes_match_golden(tmp_path):
    golden = GoldenCase(
        "resume_hash__num_token_and_chunk_hashes_match", "", tmp_path=tmp_path
    )
    for value in (500, np.float64(0.1), float("nan"), float("inf"), float("-inf")):
        same(call(new.num_token, value), golden("line_96_8"))
    same(call(new.num_token, np.array([1.0, 2.0])), golden("line_97_4"))
    phot = linear_mod.SourcePhotometry(
        source_id="sdss:7167-56604-12",
        z=1.05,
        bands=(
            linear_mod.BandMeasurement(
                band="sdss_g",
                fnu_jy=1.25,
                sigma_stat_jy=0.1,
                cal_version="cal",
                source="sdss",
                cal_frac=0.02,
            ),
        ),
    )
    contract = {"kind": "sed_model_v1", "include_cal": True}
    same(
        call(new.sed_chunk_input_hash, [phot], model_contract=contract),
        golden("line_113_4"),
    )
    same(
        call(new.sed_chunk_input_hash, [phot], model_contract={}), golden("line_119_4")
    )
    blob = tmp_path / "chunk.parquet"
    blob.write_bytes(b"parquet-bytes")
    digest = hashing.file_sha256(blob)
    same(call(new.verify_result_hash, blob, digest), golden("line_128_4"))
    same(call(new.verify_result_hash, blob, ""), golden("line_129_4"))
    same(call(new.verify_result_hash, blob, "0" * 64), golden("line_130_4"))
    same(
        call(
            new.photometry_chunk_input_hash,
            source_ids=["sdss:7167-56604-12"],
            z=[1.05, np.float64(2.0)],
            survey=["sdss"],
            input_contract={"kind": "photometry_input_v1"},
        ),
        golden("line_131_4"),
    )
    same(
        call(
            new.photometry_chunk_input_hash,
            source_ids=[],
            z=[],
            survey=[],
            input_contract={},
        ),
        golden("line_139_4"),
    )
    golden.finish()


def _touch(tmp_path: Path, names: tuple[str, ...]) -> dict[str, Path]:
    tmp_path.mkdir(parents=True, exist_ok=True)
    files = {}
    for name in names:
        path = tmp_path / f"{name}.bin"
        path.write_bytes(name.encode())
        files[name] = path
    return files


def _assert_code(got, expect, mapping):
    assert list(got["code_files"]) == list(expect["code_files"])
    assert set(got["code_files"]) == set(mapping)
    for key, mod in mapping.items():
        assert got["code_files"][key] == _code(mod)
        assert got["code_files"][key] != expect["code_files"][key]


def test_photometry_contracts_hash_qsokit_code(tmp_path):
    golden = GoldenCase(
        "resume_hash__photometry_contracts_hash_qsokit_code", "", tmp_path=tmp_path
    )
    names = ("parents", "lyke", "opt", "wise", "aw")
    files = _touch(tmp_path, names)
    kwargs = dict(
        parents_path=files["parents"],
        lyke_path=files["lyke"],
        bl_optical_path=files["opt"],
        bl_wise_path=files["wise"],
        allwise_nearest_path=files["aw"],
        fold_rule="fold-rule",
    )
    got = new.build_photometry_input_contract(**kwargs)
    for key in (
        "kind",
        "photometry_cal_version",
        "fold_rule",
        "input_files",
        "input_paths",
    ):
        same(got[key], golden("line_187_23"))
    _assert_code(
        got,
        golden("line_190_8"),
        {
            "catalogs/photometry_rows.py": rows_mod,
            "sed/sample_photometry.py": sample_mod,
            "sed/linear.py": linear_mod,
            "constants.py": constants_mod,
        },
    )
    ls_names = names + ("desi_pq", "desi_map", "north", "south", "dr16q")
    ls_files = _touch(tmp_path / "ls", ls_names)
    ls_kwargs = dict(
        parents_path=ls_files["parents"],
        lyke_path=ls_files["lyke"],
        bl_optical_path=ls_files["opt"],
        bl_wise_path=ls_files["wise"],
        ls_desi_parquet=ls_files["desi_pq"],
        ls_desi_map=ls_files["desi_map"],
        ls_sdss_north=ls_files["north"],
        ls_sdss_south=ls_files["south"],
        dr16q_path=ls_files["dr16q"],
        fold_rule="fold-rule",
        region_rule="north-south",
    )
    got_ls = new.build_photometry_ls_input_contract(**ls_kwargs)
    for key in (
        "kind",
        "photometry_cal_version",
        "fold_rule",
        "sdss_region_rule",
        "input_files",
        "input_paths",
    ):
        same(got_ls[key], golden("line_223_26"))
    _assert_code(
        got_ls,
        golden("line_226_8"),
        {
            "catalogs/photometry_rows.py": rows_mod,
            "catalogs/ls_dr9_w34.py": ls_mod,
            "sed/sample_photometry.py": sample_mod,
            "sed/linear.py": linear_mod,
            "constants.py": constants_mod,
        },
    )
    golden.finish()
