"""Resumable forced photometry of one unWISE tile.

Check the
``done_<band>.json`` sizes and sha256, build the neighbour table (including
blend partners of parents that moved into this tile), pick the PSF, and write
``<root>/<out_name>/<tile>.<band>.parquet`` plus a ``.done`` file. The ``.done``
file records the input sha256 values and ``qsokit.wise.w34_forced.CODE_VERSION``.

W3 uses the unwise_psf tile model. W4 uses the pooled empirical core when
``pooled`` is true, otherwise the per-cell core from ``core_dir``.

Deciding whether a core is accepted for science is the caller's job. Pass
the execution note in ``execution`` if it should be copied into ``.done``.
When ``execution`` is omitted the note is ``{"execution": "accepted"}``.

The batch helper uses ``qsokit.parallel.worker_pool``. On Linux that pool is
``fork_pool`` (BLAS capped at one thread, the parent's CPU mask restored). On
macOS ``start_method`` returns ``"spawn"``, because fork after the system BLAS
has loaded is unsafe. One tile is measured in the calling process.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

from qsokit.hashing import file_sha256
from qsokit.io import write_json_atomic, write_parquet_atomic
from qsokit.parallel import _limit_blas_fork_safe, capture_cpu_affinity, worker_pool
from qsokit.wise import w34_forced as F
from qsokit.wise.w34_assign import neighbours_with_moved

_BETA_EDGES = (0.0, 20.0, 42.0, 90.01)
_NOBS_EDGES = (0.0, 15.0, 23.0, np.inf)


def core_cell(abs_beta: float, nobs: float) -> str:
    """Sky cell id used by the per-cell W4 cores (``b<beta>n<coverage>``)."""
    beta_i = int(np.searchsorted(_BETA_EDGES, abs_beta, side="right") - 1)
    nobs_i = int(np.searchsorted(_NOBS_EDGES, nobs, side="right") - 1)
    return f"b{min(max(beta_i, 0), 2)}n{min(max(nobs_i, 0), 2)}"


def tile_seed(tile: str) -> int:
    """Per-tile RNG seed. W3 and W4 stay independent via ``seed + band``."""
    return int(hashlib.sha256(tile.encode()).hexdigest(), 16) % 2**31


def inputs_match(tile_dir: Path, band: str) -> tuple[dict, str | None]:
    """Return ``(files, None)`` or ``(files, reason)`` when a product disagrees."""
    files = json.loads((tile_dir / f"done_{band}.json").read_text())["files"]
    for name, meta in files.items():
        path = tile_dir / name
        if not path.is_file() or path.stat().st_size != meta["bytes"]:
            return files, f"input_incomplete:{name}"
        if file_sha256(path) != meta["sha256"]:
            return files, f"input_sha256_mismatch:{name}"
    return files, None


def _note_inputs(done: Path, band: str) -> dict | None:
    """File map recorded in a measurement ``.done``, or None for a legacy note.

    A missing ``inputs`` key, or a non-dict value, means an older note. The
    caller treats that as a cache hit so existing workdirs stay readable.
    Unreadable JSON raises ``ValueError`` or ``json.JSONDecodeError``.
    """
    note = json.loads(done.read_text())
    if not isinstance(note, dict):
        raise ValueError("measurement note is not an object")
    if "inputs" not in note or not isinstance(note["inputs"], dict):
        return None
    recorded = note["inputs"].get(band)
    if not isinstance(recorded, dict):
        return None
    return recorded


def _recorded_file_matches(path: Path, meta: object) -> bool:
    """True when ``path`` is the size and sha256 stored in one note entry."""
    if not isinstance(meta, dict):
        return False
    size = meta.get("bytes")
    digest = meta.get("sha256")
    if (
        not isinstance(size, int)
        or isinstance(size, bool)
        or not isinstance(digest, str)
    ):
        return False
    if not path.is_file() or path.stat().st_size != size:
        return False
    return file_sha256(path) == digest


def _stale_input_name(recorded: dict, tile_dir: Path) -> str | None:
    """First recorded file that is missing or no longer matches the note."""
    for name, meta in recorded.items():
        if not _recorded_file_matches(tile_dir / str(name), meta):
            return str(name)
    return None


def _inputs_match_disk(recorded: dict, tile_dir: Path) -> bool:
    """True when every recorded file is on disk with the recorded bytes and sha."""
    return _stale_input_name(recorded, tile_dir) is None


def _files_from_disk(tile_dir: Path, names: list[str]) -> tuple[dict, str | None]:
    """Hash the files actually on disk. A missing file fails the tile."""
    files: dict = {}
    for name in names:
        path = tile_dir / name
        if not path.is_file():
            return files, f"input_incomplete:{name}"
        files[name] = {"bytes": path.stat().st_size, "sha256": file_sha256(path)}
    return files, None


def _record_failure(
    root: Path, out_name: str, tile: str, band: str, message: str
) -> None:
    dest = root / out_name
    dest.mkdir(parents=True, exist_ok=True)
    with (dest / "failed.jsonl").open("a") as fh:
        fh.write(
            json.dumps({"tile": tile, "band": band, "error": message[:400]}) + "\n"
        )


def make_psf_for(
    tile: str,
    centres: dict[str, tuple[float, float]],
    psf_dir: Path,
    core_dir: Path,
    *,
    pooled: bool,
):
    """``psf_for(band, abs_beta, nobs) -> (psf, psf_id)`` for one tile.

    The W3 model and the pooled W4 core are loaded once per tile.
    """
    psf_dir = Path(psf_dir)
    core_dir = Path(core_dir)
    cache: dict[str, np.ndarray] = {}

    def psf_for(band: int, abs_beta: float, nobs: float):
        if band == 3:
            if "w3" not in cache:
                ra, dec = centres[tile]
                cache["w3"] = F.unwise_model_psf(3, ra, dec, psf_dir)
            return cache["w3"], f"unwise_psf_w3_model:{tile}"
        if pooled:
            if "pooled" not in cache:
                cache["pooled"] = np.load(core_dir / "core_pooled_w4.npy")
            return cache["pooled"], "w4_pooled_core_v1"
        cell = core_cell(abs_beta, nobs)
        return np.load(core_dir / f"core_{cell}.npy"), f"w4_empirical_core:{cell}"

    return psf_for


def _check_on_stale(on_stale: str) -> Literal["refuse", "remeasure"]:
    if on_stale == "refuse":
        return "refuse"
    if on_stale == "remeasure":
        return "remeasure"
    raise ValueError(f"on_stale must be 'refuse' or 'remeasure', got {on_stale!r}")


def _publish_measurement(
    out: Path,
    done: Path,
    frame: pd.DataFrame,
    payload: dict,
    *,
    replace: bool,
) -> None:
    """Write the parquet and its note.

    The first measurement keeps the historical compact JSON note. A replacement
    uses atomic writers and replaces the note only after the parquet replace
    has succeeded, so a crash while measuring leaves the previous pair intact.
    """
    out.parent.mkdir(parents=True, exist_ok=True)
    if not replace:
        frame.to_parquet(out, index=False)
        done.write_text(json.dumps(payload))
        return
    write_parquet_atomic(out, frame)
    write_json_atomic(done, payload)


def measure_ready_tile(
    root: Path,
    tile: str,
    band: str,
    parents: pd.DataFrame,
    *,
    psf_dir: Path,
    core_dir: Path,
    centres: dict[str, tuple[float, float]],
    out_name: str = "measurements",
    pooled: bool = True,
    execution: dict | None = None,
    on_stale: Literal["refuse", "remeasure"] = "refuse",
) -> tuple[str, str, str]:
    """Measure one tile and band. Returns ``(tile, band, status)``.

    ``status`` is ``cached``, ``done``, or ``failed``. A failure is appended
    to ``<out_name>/failed.jsonl``.

    A cache hit requires the parquet and a ``.done`` note whose recorded input
    sha256 values still match the files on disk. A note with no ``inputs`` map
    is reused as written. An unreadable note returns ``failed`` with
    ``unreadable_note`` and leaves both files in place. A hash mismatch with
    ``on_stale='refuse'`` (the default) returns ``failed`` with
    ``stale_inputs:<name>`` and also leaves both files. ``remeasure`` measures
    the bytes now on disk and atomically replaces the parquet and the note. A
    failure during that measurement leaves the previous pair in place. The
    download receipt ``done_<band>.json`` is left unchanged. The first
    measurement of a tile still requires that receipt to match the files. A
    note without a parquet is not deleted: ``refuse`` reports ``cached``, and
    ``remeasure`` writes both files only after the measurement succeeds.
    """
    # Production workers measured with one BLAS thread. Cap here too, including
    # the in-process path, and do not set KMP_AFFINITY (forked children abort).
    on_stale = _check_on_stale(on_stale)
    _limit_blas_fork_safe(1, capture_cpu_affinity())
    root = Path(root)
    out = root / out_name / f"{tile}.{band}.parquet"
    done = out.with_suffix(".done")
    tile_dir = root / tile
    replace = False
    recorded: dict | None = None
    if done.is_file() and out.is_file():
        try:
            recorded = _note_inputs(done, band)
        except (OSError, json.JSONDecodeError, UnicodeDecodeError, ValueError):
            _record_failure(root, out_name, tile, band, "unreadable_note")
            return tile, band, "failed"
        if recorded is None:
            return tile, band, "cached"
        stale = _stale_input_name(recorded, tile_dir)
        if stale is None:
            return tile, band, "cached"
        if on_stale == "refuse":
            _record_failure(root, out_name, tile, band, f"stale_inputs:{stale}")
            return tile, band, "failed"
        replace = True
    elif done.is_file() and on_stale == "refuse":
        return tile, band, "cached"
    elif done.is_file():
        replace = True
    if replace and recorded is not None:
        files, bad = _files_from_disk(tile_dir, list(recorded))
    else:
        files, bad = inputs_match(tile_dir, band)
    if bad:
        _record_failure(root, out_name, tile, band, bad)
        return tile, band, "failed"
    neighbours = neighbours_with_moved(
        pd.read_parquet(root / "neighbours" / f"{tile}.parquet"),
        parents,
        lambda other: pd.read_parquet(root / "neighbours" / f"{other}.parquet"),
    )
    psf_for = make_psf_for(tile, centres, psf_dir, core_dir, pooled=pooled)
    try:
        frame = F.measure_tile(
            tile,
            root / tile,
            parents,
            neighbours,
            psf_for,
            seed=tile_seed(tile),
            bands=(int(band[1]),),
        )
    except Exception as exc:
        _record_failure(root, out_name, tile, band, f"{type(exc).__name__}: {exc}")
        return tile, band, "failed"
    note = {"execution": "accepted"} if execution is None else dict(execution)
    _publish_measurement(
        out,
        done,
        frame,
        {
            "tile": tile,
            "band": band,
            "code": F.CODE_VERSION,
            "n": len(frame),
            "inputs": {band: files},
            **note,
        },
        replace=replace,
    )
    return tile, band, "done"


def _measure_payload(payload: tuple) -> tuple[str, str, str]:
    (
        root,
        tile,
        band,
        parents,
        psf_dir,
        core_dir,
        centres,
        out_name,
        pooled,
        execution,
        on_stale,
    ) = payload
    return measure_ready_tile(
        root,
        tile,
        band,
        parents,
        psf_dir=psf_dir,
        core_dir=core_dir,
        centres=centres,
        out_name=out_name,
        pooled=pooled,
        execution=execution,
        on_stale=on_stale,
    )


def run_tiles(
    jobs: list[tuple[str, str, pd.DataFrame]],
    *,
    root: Path,
    psf_dir: Path,
    core_dir: Path,
    centres: dict[str, tuple[float, float]],
    out_name: str = "measurements",
    pooled: bool = True,
    execution: dict | None = None,
    n_workers: int = 1,
    on_stale: Literal["refuse", "remeasure"] = "refuse",
) -> list[tuple[str, str, str]]:
    """Measure ``(tile, band, parents)`` jobs.

    One job, or ``n_workers <= 1``, runs in the calling process. Several jobs
    use ``qsokit.parallel.worker_pool``, which follows ``start_method``.
    ``on_stale`` is forwarded to :func:`measure_ready_tile`. The default
    ``refuse`` never deletes or overwrites an existing parquet or note.
    """
    payloads = [
        (
            Path(root),
            tile,
            band,
            parents,
            Path(psf_dir),
            Path(core_dir),
            centres,
            out_name,
            pooled,
            execution,
            on_stale,
        )
        for tile, band, parents in jobs
    ]
    if len(payloads) == 0:
        return []
    if n_workers <= 1 or len(payloads) == 1:
        return [_measure_payload(item) for item in payloads]
    with worker_pool(n_workers) as pool:
        return list(pool.map(_measure_payload, payloads))
