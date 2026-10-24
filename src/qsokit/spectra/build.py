"""Build rest-frame specm cubes from processed SDSS txt / DESI fits.

Physical rules match the historical ``build_specm_highl`` / ``build_specm_desi``:
rest 2220–3830 Å on ``WW``, ≥100 valid native points, err < 100× median,
complete coverage of the grid, 3000±10 Å normalization positive and
≥0.2× median λFλ. Identity is SourceId. DR16Q row numbers stay inside
SDSS file ingest.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.io import fits

from qsokit.catalogs.io import as_array, open_table
from qsokit.errors import ContractError
from qsokit.hashing import file_sha256, sha256_obj
from qsokit.ids import SourceId
from qsokit.io import write_json_atomic
from qsokit.spectra.composite import (
    SPECM_ERR_CLIP,
    SPECM_MIN_VALID,
    SPECM_NORM_MASK,
    SPECM_NORM_MIN_FRAC,
    SPECM_NWAVE,
    WW,
    WW_A,
)
from qsokit.spectra.specm import SpecmBundle, concat_specm
from qsokit.table import SOURCE_ID_COL

REASON_OK = "ok"
REASON_MISSING_FILE = "missing_file"
REASON_MISSING_ROW = "missing_catalog_row"
REASON_UNREADABLE = "unreadable"
REASON_TOO_FEW = "too_few_points"
REASON_BAD_ERR = "bad_err_median"
REASON_ERR_CLIP = "too_few_after_err_clip"
REASON_COVERAGE = "incomplete_coverage"
REASON_NORM = "bad_normalization"

REPORT_COLUMNS = (SOURCE_ID_COL, "status", "reason", "path")
CHUNK_DIRNAME = "chunks"


def specm_grid_valid(flux, err) -> bool:
    """True if a built row covers the 2220–3830 Å grid with a usable 3000 Å norm."""
    f = np.asarray(flux, dtype=float)
    e = np.asarray(err, dtype=float)
    if f.shape != WW.shape or e.shape != WW.shape:
        return False
    if not bool((np.isfinite(f) & np.isfinite(e) & (e > 0)).all()):
        return False
    flux0 = float(np.mean(f[SPECM_NORM_MASK]))
    if (not np.isfinite(flux0)) or flux0 <= 0:
        return False
    med = float(np.median(f))
    return bool(np.isfinite(med) and flux0 >= SPECM_NORM_MIN_FRAC * med)


def resample_and_normalize(
    wave, flux, err
) -> tuple[np.ndarray | None, np.ndarray | None, str]:
    """Native rest-Å spectrum → (flux, err) on ``WW``, or a fail reason."""
    w = np.asarray(wave, dtype=float)
    f = np.asarray(flux, dtype=float)
    e = np.asarray(err, dtype=float)
    if w.ndim != 1 or f.shape != w.shape or e.shape != w.shape:
        return None, None, REASON_UNREADABLE
    m = np.isfinite(w) & np.isfinite(f) & np.isfinite(e) & (e > 0)
    if int(m.sum()) < SPECM_MIN_VALID:
        return None, None, REASON_TOO_FEW
    med_e = float(np.median(e[m]))
    if not np.isfinite(med_e) or med_e <= 0:
        return None, None, REASON_BAD_ERR
    m = m & (e < SPECM_ERR_CLIP * med_e)
    if int(m.sum()) < SPECM_MIN_VALID:
        return None, None, REASON_ERR_CLIP
    w, f, e = w[m], f[m], e[m]
    if w[0] > WW_A[0] or w[-1] < WW_A[-1]:
        return None, None, REASON_COVERAGE
    fl = f * w
    er = e * w
    fl_g = np.interp(WW_A, w, fl, left=np.nan, right=np.nan)
    er_g = np.interp(WW_A, w, er, left=np.nan, right=np.nan)
    flux0 = float(np.nanmean(fl_g[SPECM_NORM_MASK]))
    med = float(np.nanmedian(fl_g))
    if (not np.isfinite(flux0)) or flux0 <= 0 or flux0 < SPECM_NORM_MIN_FRAC * med:
        return None, None, REASON_NORM
    return (
        (fl_g / flux0).astype(np.float64),
        (er_g / flux0).astype(np.float64),
        REASON_OK,
    )


def load_sdss_txt(
    path: Path,
) -> tuple[tuple[np.ndarray, np.ndarray, np.ndarray] | None, str | None]:
    path = Path(path)
    if not path.is_file():
        return None, REASON_MISSING_FILE
    try:
        data = np.loadtxt(path)
        if data.ndim != 2 or data.shape[1] < 3 or data.shape[0] < 1:
            return None, REASON_UNREADABLE
        return (data[:, 0], data[:, 1], data[:, 2]), None
    except (OSError, ValueError, TypeError):
        return None, REASON_UNREADABLE


def load_desi_fits(
    path: Path,
) -> tuple[tuple[np.ndarray, np.ndarray, np.ndarray] | None, str | None]:
    path = Path(path)
    if not path.is_file():
        return None, REASON_MISSING_FILE
    try:
        with fits.open(path, memmap=True) as handle:
            if len(handle) < 4:
                return None, REASON_UNREADABLE
            table = handle[3].data
            wave = np.asarray(table["wave_prereduced"], dtype=float)
            flux = np.asarray(table["flux_prereduced"], dtype=float)
            err = np.asarray(table["err_prereduced"], dtype=float)
        return (wave, flux, err), None
    except (OSError, ValueError, TypeError, KeyError, IndexError):
        return None, REASON_UNREADABLE


def build_one_file(
    path: Path, *, survey: str
) -> tuple[np.ndarray | None, np.ndarray | None, str]:
    if survey == "sdss":
        loaded, reason = load_sdss_txt(path)
    elif survey == "desi":
        loaded, reason = load_desi_fits(path)
    else:
        raise ContractError(f"unknown specm survey {survey!r}")
    if loaded is None:
        return None, None, str(reason)
    return resample_and_normalize(*loaded)


def sdss_row_index_by_source_id(lyke_path: Path) -> dict[str, int]:
    """DR16Q original row number (0-based file index). SDSS ingest only."""
    lyke, handle = open_table(lyke_path)
    try:
        plate = as_array(lyke, "PLATE", dtype=int)
        mjd = as_array(lyke, "MJD", dtype=int)
        fiber = as_array(lyke, "FIBERID", dtype=int)
        out: dict[str, int] = {}
        for i, (p, m, f) in enumerate(zip(plate, mjd, fiber, strict=True)):
            sid = str(SourceId.sdss(int(p), int(m), int(f)))
            if sid in out:
                raise ContractError(f"duplicate SDSS identity {sid} in DR16Q")
            out[sid] = i
        return out
    finally:
        if handle is not None:
            handle.close()


def spectrum_path_for(
    source_id: str,
    *,
    survey: str,
    spec_dir: Path,
    sdss_rows: dict[str, int] | None = None,
) -> tuple[Path | None, str | None]:
    """Resolve the processed file. Row numbers never leave SDSS ingest."""
    if survey not in ("sdss", "desi"):
        raise ContractError(f"unsupported processed-spectrum survey {survey!r}")
    sid = SourceId.parse(source_id)
    if sid.survey != survey:
        raise ContractError(f"{source_id} is not a {survey} SourceId")
    spec_dir = Path(spec_dir)
    if survey == "desi":
        return spec_dir / f"{sid.key}.fits", None
    if sdss_rows is None:
        raise ContractError("SDSS specm ingest requires DR16Q row map")
    row = sdss_rows.get(str(sid))
    if row is None:
        return None, REASON_MISSING_ROW
    return spec_dir / f"{int(row)}.txt", None


def empty_specm() -> SpecmBundle:
    return SpecmBundle(
        np.zeros((0, 2, SPECM_NWAVE), dtype=np.float64), np.array([], dtype=object)
    )


def _atomic_npy(path: Path, data: np.ndarray) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.npy")
    try:
        np.save(tmp, data)
        tmp.replace(path)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def write_specm_products(
    outdir: Path,
    *,
    bundle: SpecmBundle,
    report: pd.DataFrame,
    provenance: dict,
) -> dict[str, Path]:
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    npy = outdir / "specm.npy"
    ids_path = outdir / "specm_ids.parquet"
    report_path = outdir / "report.parquet"
    prov_path = outdir / "provenance.json"
    _atomic_npy(npy, bundle.data)
    pd.DataFrame({SOURCE_ID_COL: bundle.ids}).to_parquet(ids_path, index=False)
    missing = [c for c in REPORT_COLUMNS if c not in report.columns]
    if missing:
        raise ContractError(f"specm report missing {missing}")
    report[list(REPORT_COLUMNS)].to_parquet(report_path, index=False)
    write_json_atomic(prov_path, provenance)
    return {
        "specm": npy,
        "ids": ids_path,
        "report": report_path,
        "provenance": prov_path,
    }


def load_report(outdir: Path) -> pd.DataFrame | None:
    path = Path(outdir) / "report.parquet"
    if not path.is_file():
        return None
    return pd.read_parquet(path)


def load_provenance(outdir: Path) -> dict | None:
    path = Path(outdir) / "provenance.json"
    if not path.is_file():
        return None
    return json.loads(path.read_text())


def grid_config() -> dict:
    return {
        "nwave": int(SPECM_NWAVE),
        "lo_um": float(WW[0]),
        "hi_um": float(WW[-1]),
        "norm_lo_a": 3000.0 - 10.0,
        "norm_hi_a": 3000.0 + 10.0,
        "min_valid": int(SPECM_MIN_VALID),
        "err_clip": float(SPECM_ERR_CLIP),
        "norm_min_frac": float(SPECM_NORM_MIN_FRAC),
    }


def input_contract(source_ids, *, survey: str, spec_dir: Path) -> dict:
    if survey not in ("sdss", "desi"):
        raise ContractError(f"unsupported processed-spectrum survey {survey!r}")
    return {
        "survey": survey,
        "spec_dir": str(Path(spec_dir)),
        "grid": grid_config(),
        "source_ids": [str(SourceId.parse(s)) for s in source_ids],
    }


def _chunk_dir(outdir: Path) -> Path:
    return Path(outdir) / CHUNK_DIRNAME


def _chunk_path(outdir: Path, start: int) -> Path:
    return _chunk_dir(outdir) / f"chunk_{int(start):06d}.npz"


def _write_ok_chunk(path: Path, flux, err, ids) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.npz")
    try:
        np.savez(
            tmp,
            flux=np.asarray(flux, dtype=np.float64),
            err=np.asarray(err, dtype=np.float64),
            source_id=np.asarray(ids, dtype="U80"),
        )
        tmp.replace(path)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def _load_ok_chunk(path: Path) -> SpecmBundle:
    with np.load(path, allow_pickle=False) as handle:
        return SpecmBundle(handle["flux"], handle["source_id"], err=handle["err"])


def _chunk_paths(outdir: Path) -> list[Path]:
    folder = _chunk_dir(outdir)
    if not folder.is_dir():
        return []
    return sorted(folder.glob("chunk_*.npz"))


def _concat_chunks(outdir: Path) -> SpecmBundle:
    parts = [_load_ok_chunk(path) for path in _chunk_paths(outdir)]
    return concat_specm(parts) if parts else empty_specm()


def _write_report_and_provenance(
    outdir: Path, *, report: pd.DataFrame, provenance: dict
) -> None:
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    missing = [c for c in REPORT_COLUMNS if c not in report.columns]
    if missing:
        raise ContractError(f"specm report missing {missing}")
    report[list(REPORT_COLUMNS)].to_parquet(outdir / "report.parquet", index=False)
    write_json_atomic(outdir / "provenance.json", provenance)


def assert_resume_contract(stored: dict, incoming: dict) -> None:
    stored_hash = stored.get("input_hash")
    incoming_hash = sha256_obj(incoming)
    if not stored_hash or stored_hash != incoming_hash:
        raise ContractError("specm resume input/grid hash mismatch")
    if stored.get("grid") != incoming["grid"]:
        raise ContractError("specm resume grid mismatch")
    if stored.get("spec_dir") != incoming["spec_dir"]:
        raise ContractError("specm resume spec_dir mismatch")
    if list(stored.get("source_ids") or []) != incoming["source_ids"]:
        raise ContractError("specm resume source_ids mismatch")


def _restrict_to_wanted(bundle: SpecmBundle, wanted: list[str]) -> SpecmBundle:
    ok_set = {str(sid) for sid in bundle.ids}
    ok_wanted = [sid for sid in wanted if sid in ok_set]
    return bundle.restrict(ok_wanted) if ok_wanted else empty_specm()


def build_specm_survey(
    source_ids,
    *,
    survey: str,
    spec_dir: Path,
    outdir: Path,
    sdss_rows: dict[str, int] | None = None,
    chunk_size: int = 64,
    provenance_extra: dict | None = None,
) -> SpecmBundle:
    """Build one survey cube. Resume verifies input/grid hash; skips report IDs."""
    if survey not in ("sdss", "desi"):
        raise ContractError(f"unsupported processed-spectrum survey {survey!r}")
    wanted = [str(SourceId.parse(s)) for s in source_ids]
    if any(SourceId.parse(s).survey != survey for s in wanted):
        raise ContractError(f"build_specm_survey {survey} got mixed SourceIds")
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    existing_report = load_report(outdir)
    npy = outdir / "specm.npy"
    ids_path = outdir / "specm_ids.parquet"
    has_cube = npy.is_file() and ids_path.is_file()
    provenance = load_provenance(outdir)
    has_report = existing_report is not None
    if has_report ^ (provenance is not None):
        raise ContractError("specm report and provenance must exist together to resume")
    if has_cube and not has_report:
        raise ContractError("specm cube without report/provenance; refusing resume")
    contract = input_contract(wanted, survey=survey, spec_dir=spec_dir)
    contract_hash = sha256_obj(contract)
    done: set[str] = set()
    rows: list[dict] = []
    if has_report:
        assert_resume_contract(provenance or {}, contract)
        stored_cube = (provenance or {}).get("specm_sha256")
        if has_cube and stored_cube and stored_cube != file_sha256(npy):
            raise ContractError("specm resume cube hash mismatch")
        rows = existing_report[list(REPORT_COLUMNS)].to_dict("records")
        done = {str(r[SOURCE_ID_COL]) for r in rows}
    pending = [sid for sid in wanted if sid not in done]
    chunk_size = max(1, int(chunk_size))

    def _checkpoint(*, status: str) -> dict:
        report = (
            pd.DataFrame(rows) if rows else pd.DataFrame(columns=list(REPORT_COLUMNS))
        )
        n_ok = int((report["status"] == "ok").sum()) if len(report) else 0
        return {
            **(provenance_extra or {}),
            **contract,
            "input_hash": contract_hash,
            "status": status,
            "n_attempted": int(len(report)),
            "n_wanted": int(len(wanted)),
            "n_ok": n_ok,
            "n_missing": int((report["status"] == "missing").sum())
            if len(report)
            else 0,
            "n_invalid": int((report["status"] == "invalid").sum())
            if len(report)
            else 0,
        }

    if not pending:
        if has_cube:
            return _restrict_to_wanted(SpecmBundle.load(npy, ids_path), wanted)
        bundle = _restrict_to_wanted(_concat_chunks(outdir), wanted)
        report = (
            pd.DataFrame(rows) if rows else pd.DataFrame(columns=list(REPORT_COLUMNS))
        )
        write_specm_products(
            outdir,
            bundle=bundle,
            report=report,
            provenance=_checkpoint(status="complete"),
        )
        sealed = load_provenance(outdir) or {}
        sealed["specm_sha256"] = file_sha256(npy)
        write_json_atomic(outdir / "provenance.json", sealed)
        return bundle

    for start in range(0, len(pending), chunk_size):
        chunk = pending[start : start + chunk_size]
        flux_rows = []
        err_rows = []
        ok_ids = []
        for sid in chunk:
            path, path_reason = spectrum_path_for(
                sid, survey=survey, spec_dir=spec_dir, sdss_rows=sdss_rows
            )
            if path is None:
                rows.append(
                    {
                        SOURCE_ID_COL: sid,
                        "status": "invalid",
                        "reason": path_reason or REASON_MISSING_ROW,
                        "path": "",
                    }
                )
                continue
            fl, er, reason = build_one_file(path, survey=survey)
            status = (
                "ok"
                if reason == REASON_OK
                else ("missing" if reason == REASON_MISSING_FILE else "invalid")
            )
            rows.append(
                {
                    SOURCE_ID_COL: sid,
                    "status": status,
                    "reason": reason,
                    "path": str(path),
                }
            )
            if reason == REASON_OK:
                flux_rows.append(fl)
                err_rows.append(er)
                ok_ids.append(sid)
        if ok_ids:
            _write_ok_chunk(
                _chunk_path(outdir, len(rows) - len(chunk)),
                np.stack(flux_rows, axis=0),
                np.stack(err_rows, axis=0),
                ok_ids,
            )
        report = pd.DataFrame(rows)
        _write_report_and_provenance(
            outdir, report=report, provenance=_checkpoint(status="partial")
        )

    bundle = _restrict_to_wanted(_concat_chunks(outdir), wanted)
    report = pd.DataFrame(rows) if rows else pd.DataFrame(columns=list(REPORT_COLUMNS))
    write_specm_products(
        outdir,
        bundle=bundle,
        report=report,
        provenance=_checkpoint(status="complete"),
    )
    final = load_provenance(outdir) or {}
    final["specm_sha256"] = file_sha256(npy)
    write_json_atomic(outdir / "provenance.json", final)
    return bundle


def merge_specm_products(
    base_dir: Path,
    delta_dir: Path,
    outdir: Path,
    *,
    provenance_extra: dict,
) -> dict:
    """Union of two complete specm products by SourceId, written to ``outdir``.

    Base and delta must be disjoint by SourceId and both ``status=complete``.
    ``outdir`` may be ``base_dir`` (products are loaded before writing).
    """
    base_dir, delta_dir, outdir = Path(base_dir), Path(delta_dir), Path(outdir)
    base_prov = load_provenance(base_dir) or {}
    delta_prov = load_provenance(delta_dir) or {}
    for label, prov in (("base", base_prov), ("delta", delta_prov)):
        if prov.get("status") != "complete":
            raise ContractError(f"specm merge {label} product not complete")
    base_report = load_report(base_dir)
    delta_report = load_report(delta_dir)
    if base_report is None or delta_report is None:
        raise ContractError("specm merge requires base and delta reports")
    base_bundle = SpecmBundle.load(
        base_dir / "specm.npy", base_dir / "specm_ids.parquet"
    )
    delta_bundle = SpecmBundle.load(
        delta_dir / "specm.npy", delta_dir / "specm_ids.parquet"
    )
    overlap = set(map(str, base_bundle.ids)) & set(map(str, delta_bundle.ids))
    if overlap:
        raise ContractError(f"specm merge overlap by SourceId, e.g. {min(overlap)}")
    report = pd.concat(
        [base_report[list(REPORT_COLUMNS)], delta_report[list(REPORT_COLUMNS)]],
        ignore_index=True,
    )
    if report[SOURCE_ID_COL].duplicated().any():
        raise ContractError("specm merge duplicate SourceId in reports")
    bundle = concat_specm([base_bundle, delta_bundle])
    provenance = {
        **provenance_extra,
        "status": "complete",
        "selection": "extension_merge",
        "n_wanted": int(len(report)),
        "n_attempted": int(len(report)),
        "n_ok": int((report["status"] == "ok").sum()),
        "n_missing": int((report["status"] == "missing").sum()),
        "n_invalid": int((report["status"] == "invalid").sum()),
    }
    paths = write_specm_products(
        outdir, bundle=bundle, report=report, provenance=provenance
    )
    sealed = load_provenance(outdir) or {}
    sealed["specm_sha256"] = file_sha256(paths["specm"])
    write_json_atomic(outdir / "provenance.json", sealed)
    return sealed
