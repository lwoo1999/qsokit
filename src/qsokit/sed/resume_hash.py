"""Input/contract hashes for resumable SED and photometry chunks.

File hashes are computed once at startup. Chunk hashes reuse that contract
and must not re-read templates, RSR, or catalog FITS.
"""

from __future__ import annotations

import json
from importlib.resources import as_file, files
from pathlib import Path

import numpy as np

from qsokit.constants import PHOTOMETRY_CAL_VERSION
from qsokit.errors import ContractError
from qsokit.hashing import file_sha256, sha256_obj
from qsokit.sed.hc import BOUNDS, INITIAL_PARAMS
from qsokit.sed.linear import SourcePhotometry
from qsokit.sed.linear_fit import FIT_ERROR_POLICY, N_PARAM, TEMP_STARTS

_SED_FILE_HASHES: dict | None = None


def contract_diff_keys(stored: dict, incoming: dict) -> list[str]:
    """Names of contract fields that differ.

    A nested ``fit_sources`` object is reported by its inner names
    (``cosmology``, ``upper_limits``). A change of its ``version`` is reported
    as ``fit_sources``. When the hashes differ but no field does, the name is
    ``contents``.
    """
    if not isinstance(stored, dict) or not isinstance(incoming, dict):
        return ["contents"]
    names: list[str] = []
    for key in dict.fromkeys((*stored, *incoming)):
        left = stored.get(key, None)
        right = incoming.get(key, None)
        missing = key not in stored or key not in incoming
        if not missing and left == right:
            continue
        if key == "fit_sources" and isinstance(left, dict) and isinstance(right, dict):
            for sub in dict.fromkeys((*left, *right)):
                if sub not in left or sub not in right or left[sub] != right[sub]:
                    names.append("fit_sources" if sub == "version" else str(sub))
            continue
        names.append(str(key))
    return list(dict.fromkeys(names)) or ["contents"]


def reuse_or_refuse_model_contract(path: Path, model_contract: dict) -> dict:
    """Compare an existing manifest first. Never overwrite a mismatch.

    Compatible contracts are reused in place. Input/model change must leave
    the old file and provenance untouched. The error names the fields that
    differ (for example ``cosmology`` or ``include_cal``).
    """
    path = Path(path)
    incoming = dict(model_contract)
    if path.is_file():
        stored = json.loads(path.read_text())
        if sha256_obj(stored) != sha256_obj(incoming):
            names = ", ".join(contract_diff_keys(stored, incoming))
            raise ContractError(
                f"{path.name} differs from current model contract ({names}); "
                "refusing resume and leaving the existing manifest. "
                "Use a new directory."
            )
        return stored
    from qsokit.catalogs.allwise import write_json_atomic

    write_json_atomic(path, incoming)
    return incoming


def num_token(value) -> str:
    arr = np.asarray(value, dtype=float)
    if arr.shape != ():
        raise TypeError("num_token expects a scalar")
    x = float(arr)
    if np.isnan(x):
        return "nan"
    if np.isposinf(x):
        return "+inf"
    if np.isneginf(x):
        return "-inf"
    return format(x, ".17g")


def _rel_module_file(mod, rel: str) -> tuple[str, str]:
    path = Path(mod.__file__).resolve()
    return rel, file_sha256(path)


def _asset_file_sha256(*parts: str) -> str:
    resource = files("qsokit.assets").joinpath(*parts)
    with as_file(resource) as path:
        return file_sha256(Path(path))


def _hash_sed_files_once() -> dict:
    """Code, CLUMPY/SMC/disk templates, and RSR. Cached for the process."""
    global _SED_FILE_HASHES
    if _SED_FILE_HASHES is not None:
        return _SED_FILE_HASHES
    import qsokit.constants as constants_mod
    import qsokit.sed.hc as hc_mod
    import qsokit.sed.linear_fit as linear_fit_mod
    import qsokit.sed.models as models_mod
    import qsokit.sed.photon as photon_mod

    code_files = dict(
        (
            _rel_module_file(hc_mod, "sed/hc.py"),
            _rel_module_file(models_mod, "sed/models.py"),
            _rel_module_file(linear_fit_mod, "sed/linear_fit.py"),
            _rel_module_file(photon_mod, "sed/photon.py"),
            _rel_module_file(constants_mod, "constants.py"),
        )
    )
    templates = {
        "model/smc": _asset_file_sha256("model", "smc"),
        "model/disk": _asset_file_sha256("model", "disk"),
        "model/dust/wavelength.csv": _asset_file_sha256(
            "model", "dust", "wavelength.csv"
        ),
        "model/dust/model1.csv": _asset_file_sha256("model", "dust", "model1.csv"),
        "model/dust/model2.csv": _asset_file_sha256("model", "dust", "model2.csv"),
        "model/dust/model3.csv": _asset_file_sha256("model", "dust", "model3.csv"),
    }
    packaged = {}
    for name in ("bass-g.txt", "bass-r.txt", "kpzdccdcorr3.txt"):
        packaged[f"assets/rsr/{name}"] = _asset_file_sha256("rsr", name)
    data_rsr = {}
    for rel in (
        "U",
        "G",
        "R",
        "I",
        "Z",
        "decam/g",
        "decam/r",
        "decam/z",
        "W1",
        "W2",
        "W3",
        "W4",
    ):
        data_rsr[f"data/rsr/{rel}"] = _asset_file_sha256("survey_rsr", *rel.split("/"))
    _SED_FILE_HASHES = {
        "code_files": code_files,
        "templates": templates,
        "rsr_packaged": packaged,
        "rsr_data": data_rsr,
    }
    return _SED_FILE_HASHES


def build_sed_model_contract(*, include_cal: bool) -> dict:
    """Explicit model contract. Call once per job, not per chunk."""
    files_once = _hash_sed_files_once()
    return {
        "kind": "sed_model_v1",
        "photometry_cal_version": PHOTOMETRY_CAL_VERSION,
        "error_policy": FIT_ERROR_POLICY,
        "n_param": int(N_PARAM),
        "include_cal": bool(include_cal),
        "bounds_lb": [num_token(x) for x in np.asarray(BOUNDS.lb, dtype=float)],
        "bounds_ub": [num_token(x) for x in np.asarray(BOUNDS.ub, dtype=float)],
        "initial_params": [
            num_token(x) for x in np.asarray(INITIAL_PARAMS, dtype=float)
        ],
        "temp_starts": [num_token(x) for x in TEMP_STARTS],
        **files_once,
    }


def source_photometry_payload(phot: SourcePhotometry) -> dict:
    bands = []
    for b in phot.bands:
        bands.append(
            {
                "band": b.band,
                "fnu_jy": num_token(b.fnu_jy),
                "sigma_stat_jy": num_token(b.sigma_stat_jy),
                "cal_frac": None if b.cal_frac is None else num_token(b.cal_frac),
                "cal_version": b.cal_version,
                "source": b.source,
                "kind": b.kind,
                "ph_qual": b.ph_qual,
                "cc_flag": b.cc_flag,
            }
        )
    return {
        "source_id": phot.source_id,
        "z": num_token(phot.z),
        "chi2_error_policy": phot.chi2_error_policy,
        "bands": bands,
    }


def sed_chunk_input_hash(
    records: list[SourcePhotometry], *, model_contract: dict
) -> str:
    if not model_contract:
        raise ContractError("SED chunk hash requires model_contract from startup")
    payload = {
        "kind": "sed_chunk_v1",
        "model_contract_hash": sha256_obj(model_contract),
        "records": [source_photometry_payload(r) for r in records],
    }
    return sha256_obj(payload)


def verify_result_hash(path: Path, stored) -> None:
    got = file_sha256(path)
    if not stored:
        raise ContractError(f"{path.name} missing result_hash; refusing resume")
    if stored != got:
        raise ContractError(f"{path.name} result_hash mismatch; refusing stale chunk")


def build_photometry_input_contract(
    *,
    parents_path: Path,
    lyke_path: Path,
    bl_optical_path: Path,
    bl_wise_path: Path,
    allwise_nearest_path: Path,
    fold_rule: str,
) -> dict:
    """Original catalog files + processing code. Call once per job."""
    import qsokit.catalogs.photometry_rows as rows_mod
    import qsokit.constants as constants_mod
    import qsokit.sed.linear as linear_mod
    import qsokit.sed.sample_photometry as sample_mod

    return {
        "kind": "photometry_input_v1",
        "photometry_cal_version": PHOTOMETRY_CAL_VERSION,
        "fold_rule": str(fold_rule),
        "input_files": {
            "parents": file_sha256(parents_path),
            "lyke": file_sha256(lyke_path),
            "bl_optical": file_sha256(bl_optical_path),
            "bl_wise": file_sha256(bl_wise_path),
            "allwise_nearest": file_sha256(allwise_nearest_path),
        },
        "input_paths": {
            "parents": str(parents_path),
            "lyke": str(lyke_path),
            "bl_optical": str(bl_optical_path),
            "bl_wise": str(bl_wise_path),
            "allwise_nearest": str(allwise_nearest_path),
        },
        "code_files": dict(
            (
                _rel_module_file(rows_mod, "catalogs/photometry_rows.py"),
                _rel_module_file(sample_mod, "sed/sample_photometry.py"),
                _rel_module_file(linear_mod, "sed/linear.py"),
                _rel_module_file(constants_mod, "constants.py"),
            )
        ),
    }


def build_photometry_ls_input_contract(
    *,
    parents_path: Path,
    lyke_path: Path,
    bl_optical_path: Path,
    bl_wise_path: Path,
    ls_desi_parquet: Path,
    ls_desi_map: Path,
    ls_sdss_north: Path,
    ls_sdss_south: Path,
    dr16q_path: Path,
    fold_rule: str,
    region_rule: str,
) -> dict:
    """LS DR9 tractor W3/W4 variant inputs + processing code. Once per job."""
    import qsokit.catalogs.ls_dr9_w34 as ls_mod
    import qsokit.catalogs.photometry_rows as rows_mod
    import qsokit.constants as constants_mod
    import qsokit.sed.linear as linear_mod
    import qsokit.sed.sample_photometry as sample_mod

    input_files = {
        "parents": file_sha256(parents_path),
        "lyke": file_sha256(lyke_path),
        "bl_optical": file_sha256(bl_optical_path),
        "bl_wise": file_sha256(bl_wise_path),
        "ls_desi_parquet": file_sha256(ls_desi_parquet),
        "ls_desi_map": file_sha256(ls_desi_map),
        "ls_sdss_north": file_sha256(ls_sdss_north),
        "ls_sdss_south": file_sha256(ls_sdss_south),
        "dr16q": file_sha256(dr16q_path),
    }
    input_paths = {
        "parents": str(parents_path),
        "lyke": str(lyke_path),
        "bl_optical": str(bl_optical_path),
        "bl_wise": str(bl_wise_path),
        "ls_desi_parquet": str(ls_desi_parquet),
        "ls_desi_map": str(ls_desi_map),
        "ls_sdss_north": str(ls_sdss_north),
        "ls_sdss_south": str(ls_sdss_south),
        "dr16q": str(dr16q_path),
    }
    return {
        "kind": "photometry_input_ls_w34_v1",
        "photometry_cal_version": PHOTOMETRY_CAL_VERSION,
        "fold_rule": str(fold_rule),
        "sdss_region_rule": str(region_rule),
        "input_files": input_files,
        "input_paths": input_paths,
        "code_files": dict(
            (
                _rel_module_file(rows_mod, "catalogs/photometry_rows.py"),
                _rel_module_file(ls_mod, "catalogs/ls_dr9_w34.py"),
                _rel_module_file(sample_mod, "sed/sample_photometry.py"),
                _rel_module_file(linear_mod, "sed/linear.py"),
                _rel_module_file(constants_mod, "constants.py"),
            )
        ),
    }


def photometry_chunk_input_hash(
    *,
    source_ids: list[str],
    z,
    survey,
    input_contract: dict,
) -> str:
    if not input_contract:
        raise ContractError("photometry chunk hash requires input_contract")
    payload = {
        "kind": "photometry_chunk_v1",
        "input_contract_hash": sha256_obj(input_contract),
        "source_ids": list(source_ids),
        "z": [num_token(v) for v in z],
        "survey": [str(s) for s in survey],
    }
    return sha256_obj(payload)


EQUIVALENCE_KIND = "sed_code_equivalence_v1"
EQUIVALENT_CODE_FILE = "sed/linear_fit.py"
PRIOR_RESUME_KIND = "sed_prior_chunks_v1"


def admit_prior_contract(prior: dict, current: dict, equivalence: dict) -> None:
    """Reuse chunks completed under ``prior`` in a run under ``current`` only if
    the two contracts differ solely in the sed/linear_fit.py hash and a benchmark
    record pins exactly that old/new pair as bitwise-equal implementations.

    Prior chunks are still verified against their OWN contract (input, model and
    result hashes); nothing is re-labelled and no stale check is relaxed.
    """
    if equivalence.get("kind") != EQUIVALENCE_KIND:
        raise ContractError("prior resume needs a sed_code_equivalence_v1 record")
    if equivalence.get("bitwise_equal") is not True:
        raise ContractError("equivalence record is not bitwise_equal; refusing")
    rest_p = {k: v for k, v in prior.items() if k != "code_files"}
    rest_c = {k: v for k, v in current.items() if k != "code_files"}
    if sha256_obj(rest_p) != sha256_obj(rest_c):
        raise ContractError("prior model contract differs beyond code_files")
    code_p = dict(prior.get("code_files") or {})
    code_c = dict(current.get("code_files") or {})
    if set(code_p) != set(code_c):
        raise ContractError("prior model contract code file set differs")
    diff = sorted(k for k in code_c if code_p[k] != code_c[k])
    if diff != [EQUIVALENT_CODE_FILE]:
        raise ContractError(f"prior contract code diff {diff} is not only linear_fit")
    if equivalence.get("baseline_sha256") != code_p[EQUIVALENT_CODE_FILE]:
        raise ContractError("equivalence baseline sha != prior linear_fit sha")
    if equivalence.get("optimized_sha256") != code_c[EQUIVALENT_CODE_FILE]:
        raise ContractError("equivalence optimized sha != current linear_fit sha")
