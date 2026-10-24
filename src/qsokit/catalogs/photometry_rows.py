"""Native catalog rows keyed by SourceId. Integer indices stay inside."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from qsokit.catalogs.io import as_array, col, open_table
from qsokit.errors import AlignmentError, ContractError
from qsokit.ids import SourceId
from qsokit.table import SOURCE_ID_COL

FOLD_RULE = (
    "DESI BL duplicates fold by TARGETID when LS_ID and optical FLUX/IVAR/EBV "
    "match including NaN state; WISE uses the unique valid (mag, err>0) pair "
    "per band. Do not average, take-first, or stitch mag/err across rows. "
    "Conflicting distinct valid pairs raise. Requested SourceId duplicates "
    "are refused. Position and z come from parents."
)


def wanted_source_ids(source_ids) -> list[str]:
    out = [str(SourceId.parse(str(s))) for s in source_ids]
    if len(out) != len(set(out)):
        raise ContractError("duplicate source_id")
    return out


def align_frame_by_source_id(frame: pd.DataFrame, source_ids) -> pd.DataFrame:
    """Reorder ``frame`` to ``source_ids``. Extra catalog rows are ignored."""
    wanted = wanted_source_ids(source_ids)
    if SOURCE_ID_COL not in frame.columns:
        raise ContractError(f"missing column {SOURCE_ID_COL!r}")
    parsed = [str(SourceId.parse(str(s))) for s in frame[SOURCE_ID_COL]]
    pos: dict[str, int] = {}
    for i, sid in enumerate(parsed):
        if sid in pos:
            raise ContractError(f"duplicate source_id: {sid}")
        pos[sid] = i
    missing = [s for s in wanted if s not in pos]
    if missing:
        raise AlignmentError(
            f"catalog missing {len(missing)} source_id, e.g. {missing[0]}"
        )
    idx = [pos[s] for s in wanted]
    out = frame.iloc[idx].copy()
    out[SOURCE_ID_COL] = wanted
    return out.reset_index(drop=True)


def _same_value(a, b) -> bool:
    af = np.asarray(a, dtype=float)
    bf = np.asarray(b, dtype=float)
    if af.shape != bf.shape:
        return False
    both_nan = np.isnan(af) & np.isnan(bf)
    both_eq = np.isfinite(af) & np.isfinite(bf) & (af == bf)
    return bool(np.all(both_nan | both_eq))


def _group_positions(keys, wanted_set: set) -> dict:
    groups: dict = defaultdict(list)
    for i, key in enumerate(keys):
        if key in wanted_set:
            groups[key].append(i)
    return groups


def _require_groups(groups: dict, wanted, *, label: str) -> None:
    missing = [w for w in wanted if w not in groups]
    if missing:
        sid = missing[0]
        raise AlignmentError(f"{label} missing {len(missing)} source_id, e.g. {sid}")


def _valid_mag_err_pair(mag, err) -> tuple[float, float] | None:
    m = float(mag)
    e = float(err)
    if np.isfinite(m) and np.isfinite(e) and e > 0:
        return m, e
    return None


def _unique_wise_pair(mags, errs, *, source_id: str, band: str) -> tuple[float, float]:
    uniq: list[tuple[float, float]] = []
    for mag, err in zip(mags, errs, strict=True):
        pair = _valid_mag_err_pair(mag, err)
        if pair is None:
            continue
        if not any(pair[0] == u[0] and pair[1] == u[1] for u in uniq):
            uniq.append(pair)
    if len(uniq) > 1:
        raise ContractError(f"conflicting DESI BL {band} pairs for {source_id}: {uniq}")
    if not uniq:
        return float("nan"), float("nan")
    return uniq[0]


@dataclass(frozen=True, slots=True)
class SdssRows:
    source_id: np.ndarray
    psfflux: np.ndarray
    psfflux_ivar: np.ndarray
    extinction: np.ndarray
    w1_flux: np.ndarray
    w1_ivar: np.ndarray
    w2_flux: np.ndarray
    w2_ivar: np.ndarray
    raw_multiplicity: np.ndarray


@dataclass(frozen=True, slots=True)
class DesiOpticalRows:
    source_id: np.ndarray
    flux_g: np.ndarray
    flux_r: np.ndarray
    flux_z: np.ndarray
    ivar_g: np.ndarray
    ivar_r: np.ndarray
    ivar_z: np.ndarray
    ebv: np.ndarray
    ls_id: np.ndarray
    raw_multiplicity: np.ndarray


@dataclass(frozen=True, slots=True)
class DesiW12Rows:
    source_id: np.ndarray
    w1: np.ndarray
    w1_err: np.ndarray
    w2: np.ndarray
    w2_err: np.ndarray
    raw_multiplicity: np.ndarray


def _take_index(stored_ids, source_ids) -> tuple[list[str], np.ndarray]:
    """Map requested SourceIds onto already-loaded row arrays."""
    wanted = wanted_source_ids(source_ids)
    if not wanted:
        return wanted, np.asarray([], dtype=int)
    pos: dict[str, int] = {}
    for i, sid in enumerate(stored_ids):
        key = str(sid)
        if key in pos:
            raise ContractError(f"duplicate source_id: {key}")
        pos[key] = i
    missing = [s for s in wanted if s not in pos]
    if missing:
        raise AlignmentError(
            f"rows missing {len(missing)} source_id, e.g. {missing[0]}"
        )
    return wanted, np.asarray([pos[s] for s in wanted], dtype=int)


def take_sdss_rows(rows: SdssRows, source_ids) -> SdssRows:
    wanted, idx = _take_index(rows.source_id, source_ids)
    if not wanted:
        return SdssRows(
            source_id=np.asarray([], dtype=object),
            psfflux=np.empty((0, 5), dtype=float),
            psfflux_ivar=np.empty((0, 5), dtype=float),
            extinction=np.empty((0, 5), dtype=float),
            w1_flux=np.empty(0, dtype=float),
            w1_ivar=np.empty(0, dtype=float),
            w2_flux=np.empty(0, dtype=float),
            w2_ivar=np.empty(0, dtype=float),
            raw_multiplicity=np.empty(0, dtype=int),
        )
    return SdssRows(
        source_id=np.asarray(wanted, dtype=object),
        psfflux=np.asarray(rows.psfflux)[idx],
        psfflux_ivar=np.asarray(rows.psfflux_ivar)[idx],
        extinction=np.asarray(rows.extinction)[idx],
        w1_flux=np.asarray(rows.w1_flux)[idx],
        w1_ivar=np.asarray(rows.w1_ivar)[idx],
        w2_flux=np.asarray(rows.w2_flux)[idx],
        w2_ivar=np.asarray(rows.w2_ivar)[idx],
        raw_multiplicity=np.asarray(rows.raw_multiplicity)[idx],
    )


def take_desi_optical_rows(rows: DesiOpticalRows, source_ids) -> DesiOpticalRows:
    wanted, idx = _take_index(rows.source_id, source_ids)
    if not wanted:
        return DesiOpticalRows(
            source_id=np.asarray([], dtype=object),
            flux_g=np.empty(0, dtype=float),
            flux_r=np.empty(0, dtype=float),
            flux_z=np.empty(0, dtype=float),
            ivar_g=np.empty(0, dtype=float),
            ivar_r=np.empty(0, dtype=float),
            ivar_z=np.empty(0, dtype=float),
            ebv=np.empty(0, dtype=float),
            ls_id=np.empty(0, dtype=np.int64),
            raw_multiplicity=np.empty(0, dtype=int),
        )
    return DesiOpticalRows(
        source_id=np.asarray(wanted, dtype=object),
        flux_g=np.asarray(rows.flux_g)[idx],
        flux_r=np.asarray(rows.flux_r)[idx],
        flux_z=np.asarray(rows.flux_z)[idx],
        ivar_g=np.asarray(rows.ivar_g)[idx],
        ivar_r=np.asarray(rows.ivar_r)[idx],
        ivar_z=np.asarray(rows.ivar_z)[idx],
        ebv=np.asarray(rows.ebv)[idx],
        ls_id=np.asarray(rows.ls_id, dtype=np.int64)[idx],
        raw_multiplicity=np.asarray(rows.raw_multiplicity)[idx],
    )


def take_desi_w12_rows(rows: DesiW12Rows, source_ids) -> DesiW12Rows:
    wanted, idx = _take_index(rows.source_id, source_ids)
    if not wanted:
        return DesiW12Rows(
            source_id=np.asarray([], dtype=object),
            w1=np.empty(0, dtype=float),
            w1_err=np.empty(0, dtype=float),
            w2=np.empty(0, dtype=float),
            w2_err=np.empty(0, dtype=float),
            raw_multiplicity=np.empty(0, dtype=int),
        )
    return DesiW12Rows(
        source_id=np.asarray(wanted, dtype=object),
        w1=np.asarray(rows.w1)[idx],
        w1_err=np.asarray(rows.w1_err)[idx],
        w2=np.asarray(rows.w2)[idx],
        w2_err=np.asarray(rows.w2_err)[idx],
        raw_multiplicity=np.asarray(rows.raw_multiplicity)[idx],
    )


def load_sdss_photometry_by_id(path: Path, source_ids) -> SdssRows:
    wanted = wanted_source_ids(source_ids)
    if any(not s.startswith("sdss:") for s in wanted):
        raise ContractError("SDSS photometry loader requires sdss: SourceId")
    rec, hdul = open_table(path)
    try:
        plate = as_array(rec, "PLATE", dtype=int)
        mjd = as_array(rec, "MJD", dtype=int)
        fiber = as_array(rec, "FIBERID", dtype=int)
        wanted_keys = {}
        for sid in wanted:
            p, m, f = (int(x) for x in SourceId.parse(sid).key.split("-"))
            wanted_keys[(p, m, f)] = sid
        groups = _group_positions(
            zip(plate.tolist(), mjd.tolist(), fiber.tolist(), strict=True),
            set(wanted_keys),
        )
        _require_groups(groups, list(wanted_keys), label="DR16Q")
        idx = []
        mult = []
        for sid in wanted:
            key = tuple(int(x) for x in SourceId.parse(sid).key.split("-"))
            rows = groups[key]
            if len(rows) != 1:
                raise ContractError(f"duplicate source_id: {sid}")
            idx.append(rows[0])
            mult.append(1)
        take = np.asarray(idx, dtype=int)
        psfflux = np.asarray(col(rec, "PSFFLUX"), dtype=float)[take]
        ivar = np.asarray(col(rec, "PSFFLUX_IVAR"), dtype=float)[take]
        ext = np.asarray(col(rec, "EXTINCTION"), dtype=float)[take]
        if psfflux.ndim != 2 or psfflux.shape[1] != 5:
            raise ContractError("PSFFLUX must have shape (n, 5)")
        if ivar.shape != psfflux.shape or ext.shape != psfflux.shape:
            raise ContractError("PSFFLUX/IVAR/EXTINCTION shape mismatch")
        return SdssRows(
            source_id=np.asarray(wanted, dtype=object),
            psfflux=psfflux,
            psfflux_ivar=ivar,
            extinction=ext,
            w1_flux=as_array(rec, "W1_FLUX", "W1FLUX")[take],
            w1_ivar=as_array(rec, "W1_FLUX_IVAR", "W1FLUX_IVAR")[take],
            w2_flux=as_array(rec, "W2_FLUX", "W2FLUX")[take],
            w2_ivar=as_array(rec, "W2_FLUX_IVAR", "W2FLUX_IVAR")[take],
            raw_multiplicity=np.asarray(mult, dtype=int),
        )
    finally:
        if hdul is not None:
            hdul.close()


def _load_optical_columns(rec) -> dict[str, np.ndarray]:
    """Read optical columns once. LS_ID stays int64; never float."""
    return {
        "ls_id": as_array(rec, "LS_ID", "ls_id", dtype=np.int64),
        "ebv": as_array(rec, "EBV", "ebv"),
        "flux_g": as_array(rec, "FLUX_g", "FLUX_G"),
        "flux_r": as_array(rec, "FLUX_r", "FLUX_R"),
        "flux_z": as_array(rec, "FLUX_z", "FLUX_Z"),
        "ivar_g": as_array(rec, "FLUX_IVAR_g", "FLUX_IVAR_G"),
        "ivar_r": as_array(rec, "FLUX_IVAR_r", "FLUX_IVAR_R"),
        "ivar_z": as_array(rec, "FLUX_IVAR_z", "FLUX_IVAR_Z"),
    }


def _fold_optical_group(cols: dict[str, np.ndarray], rows, *, source_id: str) -> dict:
    take = np.asarray(rows, dtype=int)
    ls = cols["ls_id"][take]
    if np.any(ls != ls[0]):
        raise ContractError(f"conflicting DESI optical LS_ID for {source_id}")
    out = {"ls_id": np.int64(ls[0])}
    for name in ("ebv", "flux_g", "flux_r", "flux_z", "ivar_g", "ivar_r", "ivar_z"):
        arr = cols[name][take]
        first = arr[0]
        for later in arr[1:]:
            if not _same_value(first, later):
                raise ContractError(f"conflicting DESI optical {name} for {source_id}")
        out[name] = first
    return out


def load_desi_optical_by_id(path: Path, source_ids) -> DesiOpticalRows:
    wanted = wanted_source_ids(source_ids)
    if any(not s.startswith("desi:") for s in wanted):
        raise ContractError("DESI optical loader requires desi: SourceId")
    rec, hdul = open_table(path)
    try:
        tid = as_array(rec, "TARGETID", "Target_ID", dtype=np.int64)
        wanted_keys = [int(SourceId.parse(s).key) for s in wanted]
        groups = _group_positions([int(x) for x in tid], set(wanted_keys))
        _require_groups(groups, wanted_keys, label="BL optical")
        cols = _load_optical_columns(rec)
        n = len(wanted)
        flux_g = np.empty(n)
        flux_r = np.empty(n)
        flux_z = np.empty(n)
        ivar_g = np.empty(n)
        ivar_r = np.empty(n)
        ivar_z = np.empty(n)
        ebv = np.empty(n)
        ls_id = np.empty(n, dtype=np.int64)
        mult = np.empty(n, dtype=int)
        for j, sid in enumerate(wanted):
            key = int(SourceId.parse(sid).key)
            rows = groups[key]
            folded = _fold_optical_group(cols, rows, source_id=sid)
            flux_g[j] = folded["flux_g"]
            flux_r[j] = folded["flux_r"]
            flux_z[j] = folded["flux_z"]
            ivar_g[j] = folded["ivar_g"]
            ivar_r[j] = folded["ivar_r"]
            ivar_z[j] = folded["ivar_z"]
            ebv[j] = folded["ebv"]
            ls_id[j] = folded["ls_id"]
            mult[j] = len(rows)
        return DesiOpticalRows(
            source_id=np.asarray(wanted, dtype=object),
            flux_g=flux_g,
            flux_r=flux_r,
            flux_z=flux_z,
            ivar_g=ivar_g,
            ivar_r=ivar_r,
            ivar_z=ivar_z,
            ebv=ebv,
            ls_id=ls_id,
            raw_multiplicity=mult,
        )
    finally:
        if hdul is not None:
            hdul.close()


def load_desi_bl_w12_by_id(path: Path, source_ids) -> DesiW12Rows:
    wanted = wanted_source_ids(source_ids)
    if any(not s.startswith("desi:") for s in wanted):
        raise ContractError("DESI BL WISE loader requires desi: SourceId")
    rec, hdul = open_table(path)
    try:
        tid = as_array(rec, "TARGETID", "Target_ID", dtype=np.int64)
        wanted_keys = [int(SourceId.parse(s).key) for s in wanted]
        groups = _group_positions([int(x) for x in tid], set(wanted_keys))
        _require_groups(groups, wanted_keys, label="BL WISE")
        w1 = as_array(rec, "W1mag", "W1")
        w1e = as_array(rec, "e_W1mag", "e_W1", "W1_MAG_ERR")
        w2 = as_array(rec, "W2mag", "W2")
        w2e = as_array(rec, "e_W2mag", "e_W2", "W2_MAG_ERR")
        n = len(wanted)
        o1 = np.empty(n)
        o1e = np.empty(n)
        o2 = np.empty(n)
        o2e = np.empty(n)
        mult = np.empty(n, dtype=int)
        for j, sid in enumerate(wanted):
            key = int(SourceId.parse(sid).key)
            rows = groups[key]
            take = np.asarray(rows, dtype=int)
            o1[j], o1e[j] = _unique_wise_pair(
                w1[take], w1e[take], source_id=sid, band="W1"
            )
            o2[j], o2e[j] = _unique_wise_pair(
                w2[take], w2e[take], source_id=sid, band="W2"
            )
            mult[j] = len(rows)
        return DesiW12Rows(
            source_id=np.asarray(wanted, dtype=object),
            w1=o1,
            w1_err=o1e,
            w2=o2,
            w2_err=o2e,
            raw_multiplicity=mult,
        )
    finally:
        if hdul is not None:
            hdul.close()
