"""Resumable download of unWISE allwise full-depth W3/W4 tiles.

Per tile and band this fetches ``img-m.fits``, ``invvar-m.fits.gz`` and
``n-m.fits.gz``, resumes a partial ``.part`` file, checks the product, and
writes ``done_<band>.json`` with sizes and sha256.

The NERSC prefix defaults to ``qsokit.constants.UNWISE_NERSC_BASE``. Pass
``download=`` to replace the curl transfer; tests use that and do not open
the network. ``download(url, dest)`` returns True when ``dest`` is ready.
"""

from __future__ import annotations

import gzip
import json
import subprocess
import time
from collections.abc import Callable
from pathlib import Path

from astropy.io import fits

from qsokit.constants import UNWISE_NERSC_BASE
from qsokit.hashing import file_sha256

KINDS = ("img-m.fits", "invvar-m.fits.gz", "n-m.fits.gz")
TILE_SHAPE = (2048, 2048)

Download = Callable[[str, Path], bool]


def verify_product(path: Path, *, shape: tuple[int, int] = TILE_SHAPE) -> bool:
    """True when a gzip stream reads to the end, or a FITS image has ``shape``."""
    try:
        if path.name.endswith(".gz"):
            with gzip.open(path, "rb") as fh:
                while fh.read(1 << 22):
                    pass
            return True
        with fits.open(path, memmap=True) as hdul:
            return tuple(hdul[0].data.shape) == shape
    except Exception:
        return False


def curl_resume(url: str, dest: Path, retries: int = 6) -> bool:
    """Resume ``dest`` with curl. A range rejection (exit 33) drops the part."""
    tmp = dest.with_name(dest.name + ".part")
    for attempt in range(retries):
        proc = subprocess.run(
            [
                "curl",
                "-sSfL",
                "--connect-timeout",
                "30",
                "--max-time",
                "1800",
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
            return True
        if proc.returncode == 33 and tmp.exists():
            tmp.unlink()
        time.sleep(min(60, 5 * (attempt + 1)))
    return False


def product_name(tile: str, band: str, kind: str) -> str:
    return f"unwise-{tile}-{band}-{kind}"


def product_url(
    tile: str, band: str, kind: str, *, base: str = UNWISE_NERSC_BASE
) -> str:
    name = product_name(tile, band, kind)
    return f"{base}/{tile[:3]}/{tile}/{name}"


def fetch_tile_band(
    root: Path,
    tile: str,
    band: str,
    *,
    base: str = UNWISE_NERSC_BASE,
    download: Download | None = None,
) -> dict:
    """Fetch one tile and band under ``root/<tile>``.

    Cached when ``done_<band>.json`` exists.

    A failed product is deleted and the return status is ``failed`` (no done file),
    so a later call retries it.
    """
    root = Path(root)
    transfer = curl_resume if download is None else download
    tdir = root / tile
    done = tdir / f"done_{band}.json"
    if done.is_file():
        return {"tile": tile, "band": band, "status": "cached"}
    tdir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    files = {}
    for kind in KINDS:
        name = product_name(tile, band, kind)
        dest = tdir / name
        if not (dest.is_file() and verify_product(dest)):
            url = product_url(tile, band, kind, base=base)
            if not transfer(url, dest) or not verify_product(dest):
                if dest.exists():
                    dest.unlink()
                return {"tile": tile, "band": band, "status": "failed", "file": name}
        files[name] = {"bytes": dest.stat().st_size, "sha256": file_sha256(dest)}
    rec = {
        "tile": tile,
        "band": band,
        "status": "done",
        "files": files,
        "seconds": round(time.time() - t0, 1),
        "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    done.write_text(json.dumps(rec, indent=1))
    return rec
