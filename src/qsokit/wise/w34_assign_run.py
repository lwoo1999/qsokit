"""Covering-tile assignment over cached unWISE tiles.

``qsokit.wise.w34_assign`` holds the rule. This module supplies the driver:
nearest-centre tile from an allsky atlas, then the covering-tile pass on
tiles that already have ``done_<band>.json`` and an image. Nothing is
downloaded here.

Archiving the nearest-centre map and writing run summaries is left to the
caller. Call ``assign_from_nearest`` with a parent table that already has
``source_id, ra, dec, tile``.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.wcs import WCS

from qsokit.parallel import fork_pool
from qsokit.wise import w34_forced as F
from qsokit.wise.stack import assign_tiles
from qsokit.wise.w34_assign import assign_covering_tiles

N_CAND = 6
_COLUMNS = ["source_id", "tile", "tile_nearest", "assign_reason", "edge_px"]
_CTX: dict = {}


def load_centres(atlas_path: Path) -> dict[str, tuple[float, float]]:
    """Tile id to ``(ra, dec)`` degrees from an unWISE allsky atlas."""
    atlas = fits.getdata(atlas_path)
    return {
        str(tile).strip(): (float(ra), float(dec))
        for tile, ra, dec in zip(
            atlas["coadd_id"], atlas["ra"], atlas["dec"], strict=True
        )
    }


def nearest_tile_ids(ra, dec, atlas_path: Path) -> np.ndarray:
    """Nearest atlas centre for each source. One coadd id per row."""
    atlas = fits.getdata(atlas_path)
    tile_ids = np.array([str(tile).strip() for tile in atlas["coadd_id"]])
    return assign_tiles(
        np.asarray(ra, dtype=float),
        np.asarray(dec, dtype=float),
        tile_ids,
        np.asarray(atlas["ra"], dtype=float),
        np.asarray(atlas["dec"], dtype=float),
    )


def _init_worker(root: str, band: str) -> None:
    _geom.cache_clear()
    _coverage.cache_clear()
    _CTX["root"] = Path(root)
    _CTX["band"] = band


@lru_cache(maxsize=256)
def _geom(tile: str):
    root = _CTX["root"]
    band = _CTX["band"]
    image = root / tile / f"unwise-{tile}-{band}-img-m.fits"
    if not (root / tile / f"done_{band}.json").is_file() or not image.is_file():
        return None
    header = fits.getheader(image)
    return WCS(header), (int(header["NAXIS2"]), int(header["NAXIS1"]))


@lru_cache(maxsize=32)
def _coverage(tile: str):
    root = _CTX["root"]
    band_number = int(_CTX["band"][1])
    _image, ivar, _wcs, n_map = F.load_tile_band(
        root / tile, tile, band_number, return_n=True
    )
    return (ivar > 0) & (n_map > 0)


def _centre_valid(tile: str, x: float, y: float) -> bool:
    valid = _coverage(tile)
    xi, yi = int(round(x)), int(round(y))
    return bool(0 <= yi < valid.shape[0] and 0 <= xi < valid.shape[1] and valid[yi, xi])


def _assign_job(args: tuple) -> pd.DataFrame:
    group, candidates = args
    return assign_covering_tiles(
        group,
        _geom,
        _centre_valid,
        lambda ra, dec: candidates[(ra, dec)],
    )


def _candidate_map(
    parents: pd.DataFrame,
    atlas_path: Path,
    root: Path,
    band: str,
    n_cand: int,
) -> dict[tuple[float, float], list[str]]:
    atlas = fits.getdata(atlas_path)
    tile_ids = np.array([str(tile).strip() for tile in atlas["coadd_id"]])
    cached = np.array(
        [(root / tile / f"done_{band}.json").is_file() for tile in tile_ids]
    )
    tile_ids = tile_ids[cached]
    ra_tile = np.radians(np.asarray(atlas["ra"], float)[cached])
    dec_tile = np.radians(np.asarray(atlas["dec"], float)[cached])
    ra = np.radians(parents.ra.to_numpy(float))
    dec = np.radians(parents.dec.to_numpy(float))
    found: dict[tuple[float, float], list[str]] = {}
    if len(tile_ids) == 0:
        for ra_deg, dec_deg in zip(
            parents.ra.to_numpy(float), parents.dec.to_numpy(float), strict=True
        ):
            found[(ra_deg, dec_deg)] = []
        return found
    for start in range(0, len(parents), 5000):
        stop = start + 5000
        sl = slice(start, stop)
        cosd = np.sin(dec[sl, None]) * np.sin(dec_tile[None, :]) + np.cos(
            dec[sl, None]
        ) * np.cos(dec_tile[None, :]) * np.cos(ra[sl, None] - ra_tile[None, :])
        take = min(n_cand, cosd.shape[1])
        order = np.argsort(-cosd, axis=1)[:, :take]
        ra_deg = parents.ra.to_numpy(float)[sl]
        dec_deg = parents.dec.to_numpy(float)[sl]
        for one_ra, one_dec, indexes in zip(ra_deg, dec_deg, order, strict=True):
            found[(one_ra, one_dec)] = list(tile_ids[indexes])
    return found


def assign_from_nearest(
    parents: pd.DataFrame,
    root: Path,
    *,
    atlas_path: Path,
    band: str = "w4",
    n_workers: int = 1,
    n_cand: int = N_CAND,
) -> pd.DataFrame:
    """Reassign ``parents`` (columns ``source_id, ra, dec, tile``).

    ``tile`` is the nearest centre. Only tiles with ``done_<band>.json`` under
    ``root`` are candidates. ``band`` selects that done-file and the image used
    for the edge distance; ``run_w34_forced`` passes ``w4`` when W4 is requested.
    """
    root = Path(root)
    if parents.empty:
        return pd.DataFrame(columns=_COLUMNS)
    candidates = _candidate_map(parents, Path(atlas_path), root, band, n_cand)
    jobs = []
    for _tile, group in parents.groupby("tile", sort=True):
        subset = {
            key: candidates[key]
            for key in zip(
                group.ra.to_numpy(float), group.dec.to_numpy(float), strict=True
            )
        }
        jobs.append((group, subset))
    _init_worker(str(root), band)
    if n_workers <= 1 or len(jobs) <= 1:
        parts = [_assign_job(job) for job in jobs]
    else:
        with fork_pool(
            n_workers, initializer=_init_worker, initargs=(str(root), band)
        ) as pool:
            parts = list(pool.map(_assign_job, jobs))
    return pd.concat(parts, ignore_index=True)
