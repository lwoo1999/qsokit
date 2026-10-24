"""SourceId spectral coverage from processed SDSS/DESI specm products.

A row is available only if it is on the 2220–3830 Å grid with a usable
3000 Å normalization. Missing and invalid IDs are reported. Does not
load external membership cubes. Attach joins by SourceId, never by row order.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from qsokit.errors import ContractError
from qsokit.ids import SourceId
from qsokit.rundir import RunDir
from qsokit.spectra.build import specm_grid_valid
from qsokit.spectra.specm import SpecmBundle
from qsokit.table import SOURCE_ID_COL, SourceTable

SPECM_AVAILABLE_COL = "specm_available"
SPECM_COMPUTED_COL = "specm_coverage_computed"
PROCESSED_SDSS = ("spectra/sdss/specm.npy", "spectra/sdss/specm_ids.parquet")
PROCESSED_DESI = ("spectra/desi/specm.npy", "spectra/desi/specm_ids.parquet")
REPORT_SDSS = "spectra/sdss/report.parquet"
REPORT_DESI = "spectra/desi/report.parquet"


def specm_row_valid(flux, err) -> bool:
    """Grid coverage + 3000 Å norm. Not “any finite pixel”."""
    return specm_grid_valid(flux, err)


def specm_available_mask(wanted_ids, bundle: SpecmBundle) -> np.ndarray:
    """True where the SourceId exists **and** the built row meets the grid standard."""
    wanted = [str(SourceId.parse(s)) for s in wanted_ids]
    pos = {str(sid): i for i, sid in enumerate(bundle.ids)}
    out = np.zeros(len(wanted), dtype=bool)
    for j, sid in enumerate(wanted):
        i = pos.get(sid)
        if i is None:
            continue
        out[j] = specm_grid_valid(bundle.flux[i], bundle.err[i])
    return out


@dataclass(frozen=True)
class SpecmCoverage:
    source_ids: tuple[str, ...]
    available: np.ndarray
    missing_ids: tuple[str, ...]
    invalid_ids: tuple[str, ...]
    reasons: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        avail = np.asarray(self.available, dtype=bool)
        if avail.shape != (len(self.source_ids),):
            raise ContractError("SpecmCoverage.available length must match source_ids")
        object.__setattr__(self, "available", avail)

    @property
    def n_missing(self) -> int:
        return len(self.missing_ids)

    @property
    def n_invalid(self) -> int:
        return len(self.invalid_ids)


def _index_bundle(bundle: SpecmBundle) -> dict[str, int]:
    pos: dict[str, int] = {}
    for i, sid in enumerate(bundle.ids):
        key = str(SourceId.parse(sid))
        if key in pos:
            raise ContractError(f"duplicate specm source_id {key}")
        pos[key] = i
    return pos


def coverage_from_processed(
    wanted_ids,
    *,
    sdss: SpecmBundle | None = None,
    desi: SpecmBundle | None = None,
    reasons: dict[str, str] | None = None,
) -> SpecmCoverage:
    """Build coverage from processed survey cubes. No old SED membership."""
    if sdss is None and desi is None:
        raise ContractError(
            "processed SDSS/DESI specm required; refusing external membership bundles"
        )
    wanted = [str(SourceId.parse(s)) for s in wanted_ids]
    if any(s.startswith("ext:") for s in wanted):
        raise ContractError("processed SDSS/DESI coverage does not support ext")
    pos: dict[str, tuple[SpecmBundle, int]] = {}
    for bundle in (sdss, desi):
        if bundle is None:
            continue
        for sid, i in _index_bundle(bundle).items():
            if sid.startswith("ext:"):
                raise ContractError("processed SDSS/DESI bundles cannot contain ext")
            if sid in pos:
                raise ContractError(f"specm SourceId in both surveys, e.g. {sid}")
            pos[sid] = (bundle, i)
    available = np.zeros(len(wanted), dtype=bool)
    missing: list[str] = []
    invalid: list[str] = []
    reason_rows: list[tuple[str, str]] = []
    note = reasons or {}
    for j, sid in enumerate(wanted):
        hit = pos.get(sid)
        if hit is None:
            why = note.get(sid, "missing")
            if (
                why in {"missing_file", "missing", "missing_catalog_row"}
                or sid not in note
            ):
                missing.append(sid)
            else:
                invalid.append(sid)
            reason_rows.append((sid, why if sid in note else "missing"))
            continue
        bundle, i = hit
        if specm_grid_valid(bundle.flux[i], bundle.err[i]):
            available[j] = True
            reason_rows.append((sid, "ok"))
        else:
            invalid.append(sid)
            reason_rows.append((sid, note.get(sid, "invalid")))
    return SpecmCoverage(
        source_ids=tuple(wanted),
        available=available,
        missing_ids=tuple(missing),
        invalid_ids=tuple(invalid),
        reasons=tuple(reason_rows),
    )


def load_processed_bundle(npy: Path, ids: Path) -> SpecmBundle:
    npy = Path(npy)
    ids = Path(ids)
    if not npy.is_file() or not ids.is_file():
        raise ContractError(f"processed specm missing {npy} or {ids}")
    return SpecmBundle.load(npy, ids)


def _reasons_from_report(path: Path | None) -> dict[str, str]:
    if path is None or not Path(path).is_file():
        return {}
    frame = pd.read_parquet(path)
    if SOURCE_ID_COL not in frame.columns or "reason" not in frame.columns:
        raise ContractError(f"{path} is not a specm report")
    out = {}
    for sid, reason in zip(frame[SOURCE_ID_COL], frame["reason"], strict=True):
        out[str(SourceId.parse(sid))] = str(reason)
    return out


def coverage_from_processed_files(
    wanted_ids,
    *,
    sdss_npy: Path | None = None,
    sdss_ids: Path | None = None,
    desi_npy: Path | None = None,
    desi_ids: Path | None = None,
    sdss_report: Path | None = None,
    desi_report: Path | None = None,
) -> SpecmCoverage:
    if (sdss_npy is None) != (sdss_ids is None):
        raise ContractError("SDSS specm requires npy and specm_ids.parquet")
    if (desi_npy is None) != (desi_ids is None):
        raise ContractError("DESI specm requires npy and specm_ids.parquet")
    sdss = load_processed_bundle(sdss_npy, sdss_ids) if sdss_npy is not None else None
    desi = load_processed_bundle(desi_npy, desi_ids) if desi_npy is not None else None
    reasons = {**_reasons_from_report(sdss_report), **_reasons_from_report(desi_report)}
    return coverage_from_processed(wanted_ids, sdss=sdss, desi=desi, reasons=reasons)


def coverage_from_run(wanted_ids, run: RunDir) -> SpecmCoverage:
    sdss_npy = run.root / PROCESSED_SDSS[0]
    sdss_ids = run.root / PROCESSED_SDSS[1]
    desi_npy = run.root / PROCESSED_DESI[0]
    desi_ids = run.root / PROCESSED_DESI[1]
    kwargs: dict = {}
    if sdss_npy.is_file() and sdss_ids.is_file():
        kwargs["sdss_npy"] = sdss_npy
        kwargs["sdss_ids"] = sdss_ids
        report = run.root / REPORT_SDSS
        if report.is_file():
            kwargs["sdss_report"] = report
    if desi_npy.is_file() and desi_ids.is_file():
        kwargs["desi_npy"] = desi_npy
        kwargs["desi_ids"] = desi_ids
        report = run.root / REPORT_DESI
        if report.is_file():
            kwargs["desi_report"] = report
    if not kwargs:
        raise ContractError(
            "no processed SDSS/DESI specm under run/spectra/; "
            "refusing external specm membership"
        )
    return coverage_from_processed_files(wanted_ids, **kwargs)


COVERAGE_V2_GLOB = "spectral_coverage_*.parquet"


def coverage_v2_core_pass(run: RunDir, source_ids) -> np.ndarray:
    """``core_pass`` per SourceId from every coverage-v2 audit in the run.

    A SourceId audited twice must agree. Any requested SourceId without an
    audit row raises: a spectrum is never let through unaudited.
    """
    wanted = [str(SourceId.parse(s)) for s in source_ids]
    passed: dict[str, bool] = {}
    for path in sorted((run.root / "tables").glob(COVERAGE_V2_GLOB)):
        frame = pd.read_parquet(path, columns=[SOURCE_ID_COL, "core_pass"])
        for sid, ok in zip(frame[SOURCE_ID_COL], frame["core_pass"], strict=True):
            sid = str(SourceId.parse(sid))
            ok = bool(ok)
            if passed.setdefault(sid, ok) != ok:
                raise ContractError(f"coverage audits disagree for {sid}")
    missing = [s for s in wanted if s not in passed]
    if missing:
        raise ContractError(
            f"{len(missing)} spectra lack a coverage-v2 audit, e.g. {missing[0]}"
        )
    return np.array([passed[s] for s in wanted], dtype=bool)


def apply_coverage_v2(run: RunDir, sources: SourceTable) -> SourceTable:
    """AND ``core_pass`` into ``specm_available`` by SourceId."""
    avail = sources.bool_mask(SPECM_AVAILABLE_COL)
    ids = np.asarray([str(s) for s in sources.id_strings()], dtype=object)
    out = avail.copy()
    out[avail] = coverage_v2_core_pass(run, ids[avail])
    return sources.assign(specm_available=out)


def attach_specm_coverage(
    sources: SourceTable,
    bundle: SpecmBundle | SpecmCoverage,
) -> SourceTable:
    """Join coverage onto the parent by SourceId. Equal length is not identity."""
    parent_ids = [str(SourceId.parse(s)) for s in sources.id_strings()]
    if isinstance(bundle, SpecmCoverage):
        coverage = bundle
        if not coverage.source_ids:
            raise ContractError("SpecmCoverage.source_ids required to attach")
        pos = {sid: i for i, sid in enumerate(coverage.source_ids)}
        avail = np.zeros(len(parent_ids), dtype=bool)
        for j, sid in enumerate(parent_ids):
            i = pos.get(sid)
            if i is not None:
                avail[j] = bool(coverage.available[i])
    else:
        avail = specm_available_mask(parent_ids, bundle)
    return sources.assign(
        specm_available=avail,
        specm_coverage_computed=np.ones(len(sources), dtype=bool),
    )
