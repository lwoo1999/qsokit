"""LS DR9 tractor forced-photometry W3/W4 rows keyed by SourceId.

SDSS: survey-dr9-{north,south}-dr16Q-v4.fits are row-aligned to DR16Q_v4
(verified 2026-09-23). SourceId "sdss:plate-mjd-fiber" resolves to a DR16Q
row via PLATE/MJD/FIBERID. A region is filled iff RA != 0. When both are
filled, the official LS DR9 / desitarget resolve rule picks the side: north
iff DEC >= 32.375 and Galactic b > 0 (DR16Q coordinates). A source filled on
one side only uses that side; unfilled on both = W3/W4 missing.

DESI: tractor parquet joined through the parents -> ls_id map
(targetid -> ls_id, unique on both sides).

Units: tractor fluxes are AB nanomaggy; nmgy -> Jy lives in
sed.linear.ls_dr9_w34_bands. No Galactic extinction correction on WISE
bands. ivar<=0 or non-finite makes a band unavailable (omitted downstream,
never an upper limit); negative flux with ivar>0 is kept. wisemask, rchisq,
nobs, maskbits, ebv and mw_transmission ride along as provenance only and
are never gates.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from qsokit.catalogs.io import as_array, open_table
from qsokit.catalogs.photometry_rows import (
    _group_positions,
    _require_groups,
    _take_index,
    wanted_source_ids,
)
from qsokit.errors import AlignmentError, ContractError
from qsokit.ids import SourceId

LS_DR9_W34_SOURCE = "ls_dr9_tractor"
LS_DR9_NORTH_DEC_SPLIT = 32.375
SDSS_REGION_RULE = (
    "row-aligned to DR16Q_v4 (verified 2026-09-23); region filled iff RA!=0; "
    "overlap resolved by LS DR9 desitarget rule: north iff DEC>=32.375 and "
    "galactic b>0; single-side filled uses that side; neither = missing W3/W4"
)
PROVENANCE_COLS = (
    "mw_transmission_w3",
    "mw_transmission_w4",
    "nobs_w3",
    "nobs_w4",
    "rchisq_w3",
    "rchisq_w4",
    "wisemask_w1",
    "wisemask_w2",
    "maskbits",
    "ebv",
)


@dataclass(frozen=True, slots=True)
class LsW34Rows:
    """Per-source LS DR9 W3/W4 in tractor nmgy. NaN = unavailable."""

    source_id: np.ndarray
    flux_w3: np.ndarray
    ivar_w3: np.ndarray
    flux_w4: np.ndarray
    ivar_w4: np.ndarray
    provenance: dict[str, np.ndarray] = field(default_factory=dict)


def _empty_rows() -> LsW34Rows:
    return LsW34Rows(
        source_id=np.asarray([], dtype=object),
        flux_w3=np.empty(0, dtype=float),
        ivar_w3=np.empty(0, dtype=float),
        flux_w4=np.empty(0, dtype=float),
        ivar_w4=np.empty(0, dtype=float),
        provenance={},
    )


def take_ls_w34_rows(rows: LsW34Rows, source_ids) -> LsW34Rows:
    wanted, idx = _take_index(rows.source_id, source_ids)
    if not wanted:
        return _empty_rows()
    return LsW34Rows(
        source_id=np.asarray(wanted, dtype=object),
        flux_w3=np.asarray(rows.flux_w3, dtype=float)[idx],
        ivar_w3=np.asarray(rows.ivar_w3, dtype=float)[idx],
        flux_w4=np.asarray(rows.flux_w4, dtype=float)[idx],
        ivar_w4=np.asarray(rows.ivar_w4, dtype=float)[idx],
        provenance={k: np.asarray(v)[idx] for k, v in rows.provenance.items()},
    )


def sdss_row_key(plate, mjd, fiber) -> np.ndarray:
    """Unique int64 key for a (PLATE, MJD, FIBERID) triple."""
    return (
        np.asarray(plate, dtype=np.int64) * 10**10
        + np.asarray(mjd, dtype=np.int64) * 10**4
        + np.asarray(fiber, dtype=np.int64)
    )


def in_north_footprint(ra, dec) -> np.ndarray:
    """LS DR9 resolve: north iff DEC >= 32.375 and Galactic b > 0."""
    from astropy import units as u
    from astropy.coordinates import SkyCoord

    ra = np.asarray(ra, dtype=float)
    dec = np.asarray(dec, dtype=float)
    b = SkyCoord(ra=ra * u.deg, dec=dec * u.deg, frame="icrs").galactic.b.deg
    return (dec >= LS_DR9_NORTH_DEC_SPLIT) & (b > 0)


def pick_north(n_filled, s_filled, north_footprint) -> np.ndarray:
    """Filled side wins; both filled -> official footprint rule."""
    n_f = np.asarray(n_filled, dtype=bool)
    s_f = np.asarray(s_filled, dtype=bool)
    fp = np.asarray(north_footprint, dtype=bool)
    return n_f & (~s_f | fp)


def _require_wanted(wanted, *, prefix: str, label: str) -> list[str]:
    ids = wanted_source_ids(wanted)
    if any(not s.startswith(prefix) for s in ids):
        raise ContractError(f"{label} loader requires {prefix} SourceId")
    return ids


def _sdss_fits_columns(path: Path, names) -> dict[str, np.ndarray]:
    rec, hdul = open_table(path)
    try:
        return {
            "ra": as_array(rec, "RA", "ra"),
            **{n: as_array(rec, n.upper(), n) for n in names},
        }
    finally:
        if hdul is not None:
            hdul.close()


def _sdss_resolved(
    dr16q_path: Path, north_path: Path, south_path: Path, wanted: list[str], names
):
    """Row-aligned LS DR9 columns for sdss: SourceIds, region-resolved.

    Returns (pick(name) -> array with NaN where neither side is filled,
    use_north, filled).
    """
    rec, hdul = open_table(dr16q_path)
    try:
        keys = sdss_row_key(
            as_array(rec, "PLATE", dtype=np.int64),
            as_array(rec, "MJD", dtype=np.int64),
            as_array(rec, "FIBERID", dtype=np.int64),
        )
        q_ra = as_array(rec, "RA", dtype=float)
        q_dec = as_array(rec, "DEC", dtype=float)
    finally:
        if hdul is not None:
            hdul.close()
    wanted_keys = {}
    for sid in wanted:
        p, m, f = (int(x) for x in SourceId.parse(sid).key.split("-"))
        wanted_keys[p * 10**10 + m * 10**4 + f] = sid
    groups = _group_positions([int(k) for k in keys], set(wanted_keys))
    _require_groups(groups, list(wanted_keys), label="DR16Q rows")
    rows: list[int] = []
    for sid in wanted:
        p, m, f = (int(x) for x in SourceId.parse(sid).key.split("-"))
        group = groups[p * 10**10 + m * 10**4 + f]
        if len(group) != 1:
            raise ContractError(f"duplicate DR16Q rows for {sid}")
        rows.append(group[0])
    take = np.asarray(rows, dtype=int)

    north = _sdss_fits_columns(north_path, names)
    south = _sdss_fits_columns(south_path, names)
    for cols, label in ((north, "north"), (south, "south")):
        if len(cols["ra"]) != len(keys):
            raise ContractError(
                f"{label} LS table has {len(cols['ra'])} rows, "
                f"DR16Q has {len(keys)}; row alignment broken"
            )
    use_north = pick_north(
        north["ra"][take] != 0.0,
        south["ra"][take] != 0.0,
        in_north_footprint(q_ra[take], q_dec[take]),
    )
    filled = use_north | (south["ra"][take] != 0.0)

    def _pick(name: str) -> np.ndarray:
        out = np.where(use_north, north[name][take], south[name][take])
        return np.where(filled, out, np.nan)

    return _pick, use_north, filled


def load_sdss_ls_w34_by_id(
    dr16q_path: Path, north_path: Path, south_path: Path, source_ids
) -> LsW34Rows:
    """Row-aligned LS DR9 W3/W4 for sdss: SourceIds. NaN where unfilled."""
    wanted = _require_wanted(source_ids, prefix="sdss:", label="SDSS LS DR9")
    names = ("flux_w3", "flux_ivar_w3", "flux_w4", "flux_ivar_w4", *PROVENANCE_COLS)
    _pick, use_north, filled = _sdss_resolved(
        dr16q_path, north_path, south_path, wanted, names
    )
    provenance = {name: _pick(name) for name in PROVENANCE_COLS}
    provenance["use_north"] = np.where(filled, use_north.astype(float), np.nan)
    return LsW34Rows(
        source_id=np.asarray(wanted, dtype=object),
        flux_w3=_pick("flux_w3"),
        ivar_w3=_pick("flux_ivar_w3"),
        flux_w4=_pick("flux_w4"),
        ivar_w4=_pick("flux_ivar_w4"),
        provenance=provenance,
    )


def _desi_ls_rows(parquet_path: Path, map_path: Path, wanted: list[str]):
    """LS DR9 tractor table + row index for desi: SourceIds (targetid -> ls_id)."""
    mapping = pd.read_parquet(map_path)
    for name in ("targetid", "ls_id"):
        if name not in mapping.columns:
            raise ContractError(f"{map_path} missing column {name!r}")
    if mapping["targetid"].duplicated().any():
        raise ContractError("DESI parent map has duplicate targetid")
    if mapping["ls_id"].duplicated().any():
        raise ContractError("DESI parent map has duplicate ls_id")
    table = pd.read_parquet(parquet_path)
    if "ls_id" not in table.columns:
        raise ContractError(f"{parquet_path} missing column 'ls_id'")
    if table["ls_id"].duplicated().any():
        raise ContractError("LS DR9 tractor table has duplicate ls_id")

    # Preserve the oracle's iteration semantics and local names during the move.
    map_pos = {int(t): int(l) for t, l in zip(mapping["targetid"], mapping["ls_id"])}  # noqa: B905, E741
    tbl_pos = {int(l): i for i, l in enumerate(table["ls_id"])}  # noqa: E741
    idx = np.empty(len(wanted), dtype=int)
    for j, sid in enumerate(wanted):
        tid = int(SourceId.parse(sid).key)
        ls_id = map_pos.get(tid)
        if ls_id is None:
            raise AlignmentError(f"DESI parent map missing {sid}")
        row = tbl_pos.get(ls_id)
        if row is None:
            raise AlignmentError(f"LS DR9 tractor table missing ls_id for {sid}")
        idx[j] = row

    def _col(name: str) -> np.ndarray:
        if name not in table.columns:
            raise ContractError(f"{parquet_path} missing column {name!r}")
        return np.asarray(table[name], dtype=float)[idx]

    return table, idx, _col


def load_desi_ls_w34_by_id(parquet_path: Path, map_path: Path, source_ids) -> LsW34Rows:
    """LS DR9 W3/W4 for desi: SourceIds via the targetid -> ls_id map."""
    wanted = _require_wanted(source_ids, prefix="desi:", label="DESI LS DR9")
    table, idx, _col = _desi_ls_rows(parquet_path, map_path, wanted)
    provenance = {name: _col(name) for name in PROVENANCE_COLS if name in table.columns}
    provenance["ls_id"] = np.asarray(table["ls_id"], dtype=np.int64)[idx]
    return LsW34Rows(
        source_id=np.asarray(wanted, dtype=object),
        flux_w3=_col("flux_w3"),
        ivar_w3=_col("flux_ivar_w3"),
        flux_w4=_col("flux_w4"),
        ivar_w4=_col("flux_ivar_w4"),
        provenance=provenance,
    )


W12_PROVENANCE_COLS = (
    "release",
    "nobs_w1",
    "nobs_w2",
    "rchisq_w1",
    "rchisq_w2",
    "wisemask_w1",
    "wisemask_w2",
    "mw_transmission_w1",
    "mw_transmission_w2",
)


@dataclass(frozen=True, slots=True)
class LsW12Rows:
    """Per-source LS DR9 tractor W1/W2 (AB nmgy, unWISE forced photometry).

    NaN = unavailable. Never replaced by BL/AllWISE values.
    """

    source_id: np.ndarray
    flux_w1: np.ndarray
    ivar_w1: np.ndarray
    flux_w2: np.ndarray
    ivar_w2: np.ndarray
    provenance: dict[str, np.ndarray] = field(default_factory=dict)


def load_desi_ls_w12_by_id(parquet_path: Path, map_path: Path, source_ids) -> LsW12Rows:
    """LS DR9 W1/W2 for desi: SourceIds via the same targetid -> ls_id map."""
    wanted = _require_wanted(source_ids, prefix="desi:", label="DESI LS DR9 W1/W2")
    table, idx, _col = _desi_ls_rows(parquet_path, map_path, wanted)
    provenance = {
        name: _col(name) for name in W12_PROVENANCE_COLS if name in table.columns
    }
    provenance["ls_id"] = np.asarray(table["ls_id"], dtype=np.int64)[idx]
    return LsW12Rows(
        source_id=np.asarray(wanted, dtype=object),
        flux_w1=_col("flux_w1"),
        ivar_w1=_col("flux_ivar_w1"),
        flux_w2=_col("flux_w2"),
        ivar_w2=_col("flux_ivar_w2"),
        provenance=provenance,
    )


def take_ls_w12_rows(rows: LsW12Rows, source_ids) -> LsW12Rows:
    wanted, idx = _take_index(rows.source_id, source_ids)
    if not wanted:
        return LsW12Rows(
            np.asarray([], dtype=object),
            *(np.empty(0) for _ in range(4)),
            provenance={},
        )
    return LsW12Rows(
        source_id=np.asarray(wanted, dtype=object),
        flux_w1=np.asarray(rows.flux_w1, dtype=float)[idx],
        ivar_w1=np.asarray(rows.ivar_w1, dtype=float)[idx],
        flux_w2=np.asarray(rows.flux_w2, dtype=float)[idx],
        ivar_w2=np.asarray(rows.ivar_w2, dtype=float)[idx],
        provenance={k: np.asarray(v)[idx] for k, v in rows.provenance.items()},
    )


def load_sdss_ls_w12_by_id(
    dr16q_path: Path, north_path: Path, south_path: Path, source_ids
) -> LsW12Rows:
    """Row-aligned LS DR9 W1/W2 for sdss: SourceIds (same resolver as W3/W4).

    NaN where neither region is filled: the band is then absent downstream and
    never replaced by DR16Q/AllWISE values.
    """
    wanted = _require_wanted(source_ids, prefix="sdss:", label="SDSS LS DR9 W1/W2")
    prov = tuple(n for n in W12_PROVENANCE_COLS if n != "release") + ("release",)
    names = ("flux_w1", "flux_ivar_w1", "flux_w2", "flux_ivar_w2", *prov)
    _pick, use_north, filled = _sdss_resolved(
        dr16q_path, north_path, south_path, wanted, names
    )
    provenance = {name: _pick(name) for name in prov}
    provenance["use_north"] = np.where(filled, use_north.astype(float), np.nan)
    return LsW12Rows(
        source_id=np.asarray(wanted, dtype=object),
        flux_w1=_pick("flux_w1"),
        ivar_w1=_pick("flux_ivar_w1"),
        flux_w2=_pick("flux_w2"),
        ivar_w2=_pick("flux_ivar_w2"),
        provenance=provenance,
    )


def ls_w34_paths_from_config(*, data_paths: dict) -> dict[str, Path]:
    cfg = data_paths.get("ls_dr9") or {}
    out: dict[str, Path] = {}
    for name in (
        "desi_parquet",
        "desi_parent_map",
        "sdss_north",
        "sdss_south",
        "dr16q",
    ):
        raw = cfg.get(name)
        path = Path(raw) if raw else Path("")
        if not path.is_file():
            raise ContractError(f"missing ls_dr9.{name}: {path}")
        out[name] = path
    return out


def load_ls_w34_by_id(paths: dict[str, Path], source_ids) -> LsW34Rows:
    """Both surveys, realigned to the requested SourceId order."""
    wanted = wanted_source_ids(source_ids)
    if not wanted:
        return _empty_rows()
    if any(s.startswith("ext:") for s in wanted):
        raise ContractError("LS survey-row readers do not support ext: SourceIds")
    sdss_ids = [s for s in wanted if s.startswith("sdss:")]
    desi_ids = [s for s in wanted if s.startswith("desi:")]
    parts: list[LsW34Rows] = []
    if sdss_ids:
        parts.append(
            load_sdss_ls_w34_by_id(
                paths["dr16q"], paths["sdss_north"], paths["sdss_south"], sdss_ids
            )
        )
    if desi_ids:
        parts.append(
            load_desi_ls_w34_by_id(
                paths["desi_parquet"], paths["desi_parent_map"], desi_ids
            )
        )
    merged = LsW34Rows(
        source_id=np.concatenate([p.source_id for p in parts]),
        flux_w3=np.concatenate([p.flux_w3 for p in parts]),
        ivar_w3=np.concatenate([p.ivar_w3 for p in parts]),
        flux_w4=np.concatenate([p.flux_w4 for p in parts]),
        ivar_w4=np.concatenate([p.ivar_w4 for p in parts]),
        provenance={
            k: np.concatenate([p.provenance[k] for p in parts])
            for k in parts[0].provenance
            if all(k in p.provenance for p in parts)
        },
    )
    return take_ls_w34_rows(merged, wanted)
