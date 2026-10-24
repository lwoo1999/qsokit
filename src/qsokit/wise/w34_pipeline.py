"""User entry: source table to unWISE W3/W4 forced photometry.

``run_w34_forced`` assigns tiles, downloads coadds, queries LS DR9
neighbours, and measures. It returns the measurement table (one row per
source and band) on the core flux scale, before the AllWISE-transfer
factor K. ``forced_photometry_rows`` multiplies flux and sigma by K and
emits the long-table columns used by the SED fitter.

The W4 kernel and K were derived from an SDSS/DESI quasar sample. They are
not a general calibration: a much fainter sample, or a sky region unlike
that sample, can land outside the range that was checked. Held-out tests
T1-T3 passed. The frozen A2/A3 injection tests did not, so
``scientific_acceptance`` is false and W4 fluxes are provisional. No W3
image-photometry K is packaged. The acceptance state lives in
``qsokit/assets/w34/w4_transfer_k.json`` and in this docstring.

``fetch(url, dest) -> bool`` replaces the NERSC download. ``tap(query)``
replaces the Data Lab query. Both default to the real clients. Tests pass
fakes and do not use the network.

``workdir/w34_manifest.json`` binds the source set, bands, and the sha256 of
the atlas, PSF, and core files actually used. A different manifest raises
``ContractError`` naming the keys and leaves the file in place. The same
manifest reuses downloads, neighbour tables, and measurements.
``w34_run.json`` is only a short summary of the finished run.
"""

from __future__ import annotations

import json
import os
import shutil
import struct
from pathlib import Path

import numpy as np
import pandas as pd

from qsokit.catalogs.datalab import TapFn, tap_csv
from qsokit.errors import ContractError
from qsokit.hashing import file_sha256
from qsokit.ids import SourceId, as_source_id
from qsokit.io import write_json_atomic
from qsokit.wise.w34_assets import packaged_k_w4, w34_dir
from qsokit.wise.w34_assign_run import (
    assign_from_nearest,
    load_centres,
    nearest_tile_ids,
)
from qsokit.wise.w34_fetch import Download, fetch_tile_band
from qsokit.wise.w34_forced import CODE_VERSION
from qsokit.wise.w34_measure import run_tiles
from qsokit.wise.w34_neighbours import fetch_tile
from qsokit.wise.w34_rows import USER_K_CAL_VERSION, w34_rows

_REQUIRED = ("source_id", "ra", "dec")
_MANIFEST_NAME = "w34_manifest.json"
_MANIFEST_KEYS = ("kind", "code", "bands", "sources", "atlas_sha256", "files")


def resolve_workers(n_workers: int | None) -> int:
    """``None`` means ``min(4, cpu_count)`` so a laptop does not open a huge pool."""
    if n_workers is None:
        return max(1, min(4, os.cpu_count() or 1))
    if int(n_workers) < 1:
        raise ContractError("n_workers must be >= 1")
    return int(n_workers)


def forced_photometry_rows(
    meas: pd.DataFrame,
    *,
    k_w4: float | None = None,
    k_w3: float = 1.0,
) -> pd.DataFrame:
    """Long table. W4 flux and sigma are multiplied by ``k_w4`` (packaged K by default).

    There is no packaged W3 image-photometry K. ``k_w3`` defaults to 1. The
    W3 image fluxes are therefore returned unscaled. ``k_w4=None`` or a value
    equal to ``packaged_k_w4()`` keeps ``cal_version`` on the packaged
    AllWISE-transfer string. Any other K sets ``cal_version`` to
    ``USER_K_CAL_VERSION`` and does not claim that calibration.
    """
    packaged = packaged_k_w4()
    scale_w4 = packaged if k_w4 is None else float(k_w4)
    frame = w34_rows(meas, {"wise_w3": float(k_w3), "wise_w4": scale_w4})
    if k_w4 is not None and float(k_w4) != packaged:
        frame = frame.copy()
        frame["cal_version"] = USER_K_CAL_VERSION
    return frame


def _canonical_source_id(raw: object) -> str:
    if isinstance(raw, SourceId):
        return str(raw)
    if isinstance(raw, str):
        parsed = as_source_id(raw)
        if str(parsed) != raw:
            raise ValueError(raw)
        return str(parsed)
    raise TypeError(raw)


def _validate_sources(sources: pd.DataFrame) -> pd.DataFrame:
    """Canonical ids and finite ra/dec. Returns ``source_id, ra, dec``."""
    missing = [name for name in _REQUIRED if name not in sources.columns]
    if missing:
        raise ContractError(f"sources need columns {missing}")
    canonical: list[str] = []
    bad_ids: list[object] = []
    for raw in sources["source_id"].tolist():
        try:
            canonical.append(_canonical_source_id(raw))
        except (TypeError, ValueError):
            bad_ids.append(raw)
    if bad_ids:
        raise ContractError(f"non-canonical source_id: {bad_ids!r}")
    dupes: list[str] = []
    seen: set[str] = set()
    for sid in canonical:
        if sid in seen and sid not in dupes:
            dupes.append(sid)
        seen.add(sid)
    if dupes:
        raise ContractError(f"duplicate source_id: {dupes!r}")
    ra_out: list[float] = []
    dec_out: list[float] = []
    bad_coord: list[str] = []
    for sid, ra, dec in zip(
        canonical, sources["ra"].tolist(), sources["dec"].tolist(), strict=True
    ):
        try:
            ra_f = float(ra)
            dec_f = float(dec)
        except (TypeError, ValueError):
            bad_coord.append(sid)
            continue
        if not (
            np.isfinite(ra_f)
            and np.isfinite(dec_f)
            and 0.0 <= ra_f <= 360.0
            and -90.0 <= dec_f <= 90.0
        ):
            bad_coord.append(sid)
            continue
        ra_out.append(float(np.float64(ra_f)))
        dec_out.append(float(np.float64(dec_f)))
    if bad_coord:
        raise ContractError(f"non-finite or out-of-range ra/dec: {bad_coord!r}")
    return pd.DataFrame({"source_id": canonical, "ra": ra_out, "dec": dec_out})


def _coord_token(value: float) -> str:
    """Bit-exact little-endian float64 hex. Row order does not enter the manifest."""
    return struct.pack("<d", np.float64(value)).hex()


def _sha256_existing(path: Path, label: str) -> str:
    if not path.is_file():
        raise ContractError(f"{label} is missing: {path}")
    return file_sha256(path)


def _bound_files(
    psf_dir: Path, core_dir: Path, bands: tuple[str, ...]
) -> dict[str, str]:
    """Sha256 of the PSF and core files this run will actually read."""
    bound: dict[str, str] = {}
    if "w3" in bands:
        path = psf_dir / "psf_model_w3.fits"
        bound["psf_model_w3.fits"] = _sha256_existing(path, "W3 PSF")
    if "w4" in bands:
        path = core_dir / "core_pooled_w4.npy"
        bound["core_pooled_w4.npy"] = _sha256_existing(path, "W4 core")
    return bound


def _manifest_body(
    sources: pd.DataFrame,
    bands: tuple[str, ...],
    atlas_sha: str,
    files: dict[str, str],
) -> dict:
    rows = [
        {
            "source_id": str(sid),
            "ra": _coord_token(ra),
            "dec": _coord_token(dec),
        }
        for sid, ra, dec in zip(
            sources["source_id"], sources["ra"], sources["dec"], strict=True
        )
    ]
    rows.sort(key=lambda row: row["source_id"])
    return {
        "kind": "w34_run_v1",
        "code": CODE_VERSION,
        "bands": sorted(bands),
        "sources": rows,
        "atlas_sha256": atlas_sha,
        "files": files,
    }


def _manifest_diff_keys(stored: dict, incoming: dict) -> list[str]:
    if not isinstance(stored, dict):
        return ["kind"]
    return [key for key in _MANIFEST_KEYS if stored.get(key) != incoming.get(key)]


def _refuse_manifest(names: list[str]) -> None:
    listed = ", ".join(names) if names else "contents"
    raise ContractError(
        f"w34 manifest differs ({listed}); refusing resume. Use a new workdir."
    )


def _load_manifest(path: Path) -> dict:
    try:
        stored = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise ContractError(
            f"{path.name} is unreadable; refusing resume. Use a new workdir."
        ) from exc
    if not isinstance(stored, dict):
        raise ContractError(
            f"{path.name} is unreadable; refusing resume. Use a new workdir."
        )
    return stored


def _prepare_workdir(
    workdir: Path, incoming: dict, atlas_src: Path, atlas_dest: Path
) -> None:
    """Write the manifest once, or refuse without overwriting it.

    The atlas copy is the file hashed into the manifest. An existing copy
    whose bytes differ is left in place and the run stops.
    """
    workdir.mkdir(parents=True, exist_ok=True)
    path = workdir / _MANIFEST_NAME
    atlas_sha = incoming["atlas_sha256"]
    if path.is_file():
        names = _manifest_diff_keys(_load_manifest(path), incoming)
        if names:
            _refuse_manifest(names)
    if not atlas_dest.is_file():
        shutil.copyfile(atlas_src, atlas_dest)
    if not atlas_dest.is_file() or file_sha256(atlas_dest) != atlas_sha:
        _refuse_manifest(["atlas_sha256"])
    if not path.is_file():
        write_json_atomic(path, incoming)


def _assert_one_row(
    measured: pd.DataFrame, sources: pd.DataFrame, bands: tuple[str, ...]
) -> None:
    expected = sorted(
        (str(sid), f"wise_{band}") for sid in sources["source_id"] for band in bands
    )
    if measured.empty:
        got: list[tuple[str, str]] = []
    else:
        got = sorted(
            zip(
                measured["source_id"].astype(str),
                measured["band"].astype(str),
                strict=True,
            )
        )
    if got != expected:
        raise ContractError(
            "measurement rows are not one per (source, band); "
            "refusing resume. Use a new workdir."
        )


def _in_source_order(frame: pd.DataFrame, source_ids: pd.Series) -> pd.DataFrame:
    rank = {sid: i for i, sid in enumerate(source_ids)}
    return frame.sort_values(
        "source_id", key=lambda col: col.map(rank), kind="stable"
    ).reset_index(drop=True)


def _fetch_missing(
    workdir: Path,
    tiles,
    band: str,
    download: Download | None,
) -> None:
    for tile in list(dict.fromkeys(tiles)):
        rec = fetch_tile_band(workdir, str(tile), band, download=download)
        if rec["status"] == "failed":
            raise ContractError(
                f"tile download failed for {tile} {band}: {rec.get('file')}"
            )


def _neighbours_or_raise(rec: dict, tile: str) -> None:
    if rec["status"] == "failed":
        raise ContractError(f"neighbour query failed for {tile}: {rec.get('error')}")


def run_w34_forced(
    sources: pd.DataFrame,
    workdir,
    *,
    bands: tuple[str, ...] = ("w4",),
    n_workers: int | None = None,
    fetch: Download | None = None,
    tap: TapFn | None = None,
    psf_dir: Path | None = None,
    atlas_path: Path | None = None,
    core_dir: Path | None = None,
) -> pd.DataFrame:
    """Measure ``sources`` (``source_id, ra, dec``) and return the measurement table.

    Source ids must already be canonical (``desi:<int>``, ``sdss:<plate-mjd-fiber>``,
    or ``ext:<name>``). Ra must be finite and in ``[0, 360]``; dec must be finite
    and in ``[-90, 90]``. Duplicate ids are refused by name.

    K is not applied here and is not stored. Pass it to ``forced_photometry_rows``.
    The measurement ``.done`` note is ``packaged_provisional_kernel`` because
    the packaged W4 core is not a scientifically accepted calibration.

    A workdir whose ``w34_manifest.json`` does not match this source set, these
    bands, or the atlas, PSF, and core files actually used raises ``ContractError``
    naming the keys. Use a new workdir. The manifest is written before the
    downloads, so a crashed run resumes when the manifest still matches.
    """
    sources = _validate_sources(sources)
    bands = tuple(bands)
    if not bands or any(band not in ("w3", "w4") for band in bands):
        raise ContractError("bands must be a non-empty subset of ('w3', 'w4')")
    workers = resolve_workers(n_workers)
    workdir = Path(workdir)
    assets = w34_dir()
    atlas_src = (
        Path(atlas_path) if atlas_path is not None else assets / "allsky-atlas.fits"
    )
    psf_dir = Path(psf_dir) if psf_dir is not None else assets
    core_dir = Path(core_dir) if core_dir is not None else assets
    incoming = _manifest_body(
        sources,
        bands,
        _sha256_existing(atlas_src, "atlas"),
        _bound_files(psf_dir, core_dir, bands),
    )
    atlas_dest = workdir / "allsky-atlas.fits"
    _prepare_workdir(workdir, incoming, atlas_src, atlas_dest)
    query = tap_csv if tap is None else tap
    centres = load_centres(atlas_dest)
    nearest = nearest_tile_ids(sources["ra"], sources["dec"], atlas_dest)
    staged = sources.loc[:, ["source_id", "ra", "dec"]].copy()
    staged["tile"] = nearest
    cover_band = "w4" if "w4" in bands else bands[0]
    for band in bands:
        _fetch_missing(workdir, staged["tile"].unique(), band, fetch)
    assigned = assign_from_nearest(
        staged,
        workdir,
        atlas_path=atlas_dest,
        band=cover_band,
        n_workers=workers,
    )
    if (
        len(assigned) != len(sources)
        or assigned["source_id"].duplicated().any()
        or set(assigned["source_id"]) != set(sources["source_id"])
    ):
        raise ContractError("assignment lost/duplicated parents")
    assigned = assigned.merge(
        staged[["source_id", "ra", "dec"]], on="source_id", how="left"
    )
    assigned = _in_source_order(assigned, sources["source_id"])
    extra = set(assigned["tile"]) - set(staged["tile"])
    for band in bands:
        _fetch_missing(workdir, extra, band, fetch)
    (workdir / "neighbours").mkdir(parents=True, exist_ok=True)
    for tile, group in staged.groupby("tile", sort=True):
        rec = fetch_tile(workdir, str(tile), *centres[str(tile)], group, tap=query)
        _neighbours_or_raise(rec, str(tile))
    for tile, group in assigned.groupby("tile", sort=True):
        done = workdir / "neighbours" / f"{tile}.done"
        if done.is_file():
            continue
        rec = fetch_tile(workdir, str(tile), *centres[str(tile)], group, tap=query)
        _neighbours_or_raise(rec, str(tile))
    execution = {
        "execution": "packaged_provisional_kernel",
        "scientific_acceptance": False,
    }
    jobs = [
        (str(tile), band, group)
        for band in bands
        for tile, group in assigned.groupby("tile", sort=False)
    ]
    results = run_tiles(
        jobs,
        root=workdir,
        psf_dir=psf_dir,
        core_dir=core_dir,
        centres=centres,
        out_name="measurements",
        pooled=True,
        execution=execution,
        n_workers=1 if len(jobs) <= 1 else workers,
        on_stale="remeasure",
    )
    failed = [f"{tile} {band}" for tile, band, state in results if state == "failed"]
    if failed:
        raise ContractError(f"measurement failed for {failed}")
    frames = [
        pd.read_parquet(workdir / "measurements" / f"{tile}.{band}.parquet")
        for tile, band, _state in results
    ]
    measured = (
        pd.DataFrame()
        if not frames
        else _in_source_order(
            pd.concat(frames, ignore_index=True), sources["source_id"]
        )
    )
    _assert_one_row(measured, sources, bands)
    write_json_atomic(
        workdir / "w34_run.json",
        {
            "bands": list(bands),
            "scientific_acceptance": False,
            "n_source": int(len(sources)),
            "n_row": int(len(measured)),
            "code": CODE_VERSION,
        },
    )
    return measured
