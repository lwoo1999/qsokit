"""Download missing unWISE coadd tiles. Stacking stays in ``stack.py``."""

from __future__ import annotations

import subprocess
import time
from pathlib import Path

import numpy as np
from astropy.table import Table

from qsokit.constants import UNWISE_ATLAS_NAME, UNWISE_NERSC_BASE
from qsokit.wise.stack import assign_tiles


def _fetch(url: str, dest: Path, retries: int = 8) -> None:
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and dest.stat().st_size > 0:
        return
    tmp = dest.with_suffix(dest.suffix + ".part")
    last = None
    for attempt in range(retries):
        # Resume .part on curl 18 (partial) / 28 (max-time). Restart if the
        # server rejects ranges (33) so a truncated file is not kept.
        proc = subprocess.run(
            [
                "curl",
                "-sSfL",
                "--connect-timeout",
                "30",
                "--max-time",
                "3600",
                "-C",
                "-",
                "-o",
                str(tmp),
                url,
            ],
            check=False,
        )
        if proc.returncode == 0 and tmp.is_file() and tmp.stat().st_size > 0:
            tmp.replace(dest)
            return
        last = proc.returncode
        if proc.returncode == 33 and tmp.exists():
            tmp.unlink()
        time.sleep(min(60, 5 * (attempt + 1)))
    raise RuntimeError(f"download failed ({last}): {url}")


def _as_dirs(tiledirs) -> list[Path]:
    if isinstance(tiledirs, (list, tuple)):
        return [Path(p) for p in tiledirs]
    return [Path(tiledirs)]


def tile_fits(tiledirs, tid: str, band: str) -> Path | None:
    name = f"unwise-{tid}-{band}-img-m.fits"
    for root in _as_dirs(tiledirs):
        path = root / tid / name
        if path.is_file():
            return path
    return None


def load_atlas(tiledirs) -> Table:
    dirs = _as_dirs(tiledirs)
    for root in dirs:
        path = root / UNWISE_ATLAS_NAME
        if path.is_file():
            return Table.read(path, hdu=1)
    dest = dirs[-1] / UNWISE_ATLAS_NAME
    _fetch(f"{UNWISE_NERSC_BASE}/{UNWISE_ATLAS_NAME}", dest)
    return Table.read(dest, hdu=1)


def ensure_unwise_tiles(
    ra,
    dec,
    *,
    search_dirs,
    dest_dir,
    bands=("w3", "w4"),
) -> list[Path]:
    """Make sure every source has W3/W4 coadds. Writes only into ``dest_dir``."""
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    search = [Path(d) for d in search_dirs if Path(d).is_dir()]
    if dest_dir not in search:
        search.append(dest_dir)
    atlas = load_atlas(search)
    tra = np.asarray(atlas["ra"], dtype=float)
    tdec = np.asarray(atlas["dec"], dtype=float)
    tile_ids = np.array(
        [
            (x.decode() if isinstance(x, (bytes, np.bytes_)) else str(x)).strip()
            for x in atlas["coadd_id"]
        ]
    )
    assigned = assign_tiles(
        np.asarray(ra, dtype=float),
        np.asarray(dec, dtype=float),
        tile_ids,
        tra,
        tdec,
    )
    unique = np.unique(assigned)
    for tid in unique:
        tid = str(tid)
        for band in bands:
            if tile_fits(search, tid, band) is not None:
                continue
            sub = tid[:3]
            url = f"{UNWISE_NERSC_BASE}/{sub}/{tid}/unwise-{tid}-{band}-img-m.fits"
            print(f"unwise fetch {tid} {band}", flush=True)
            _fetch(url, dest_dir / tid / f"unwise-{tid}-{band}-img-m.fits")
    return search
