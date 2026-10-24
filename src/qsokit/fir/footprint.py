"""H-ATLAS footprint.

``contains`` is the membership test: in-field and a stamp that is fully
shaped and within the caller-supplied NaN and zero fractions.
``wcs_in_bounds`` is audit-only (pixel in map). Map paths, stamp size and
the two fractions are arguments.
"""

# ruff: noqa: E402
from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from qsokit.parallel import pdeathsig, pin_blas_threads

pin_blas_threads()

import multiprocessing as mp

import numpy as np
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.nddata import Cutout2D
from astropy.wcs import WCS

DEFAULT_250UM = (
    "hatlas/HATLAS_GAMA9_DR1_BACKSUB250.FITS",
    "hatlas/HATLAS_GAMA12_DR1_BACKSUB250.FITS",
    "hatlas/HATLAS_GAMA15_DR1_BACKSUB250.FITS",
    "hatlas/HATLAS_NGP_DR2_BACKSUB250.FITS",
)


def _resolve_maps(maps: Sequence[Path | str]) -> list[Path]:
    paths = [Path(m) for m in maps]
    missing = [p for p in paths if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"H-ATLAS map not found: {missing[0]}")
    return paths


def _stamp_pix(wcs: WCS, *, stamp_arcmin: float) -> int:
    pixscale = abs(wcs.pixel_scale_matrix[0, 0]) * 3600.0
    n = int(round(stamp_arcmin * 60.0 / pixscale))
    if n % 2 == 0:
        n += 1
    return n


def wcs_in_bounds(ra, dec, *, maps: Sequence[Path | str]) -> np.ndarray:
    """True if the WCS pixel is inside any map. Does not check stamp quality."""
    coords = SkyCoord(ra=ra, dec=dec, unit="deg", frame="icrs")
    inside = np.zeros(len(np.atleast_1d(ra)), dtype=bool)
    for path in _resolve_maps(maps):
        with fits.open(path) as hdul:
            wcs = WCS(hdul[0].header, naxis=2)
            ny, nx = hdul[0].data.shape[-2:]
        x, y = wcs.world_to_pixel(coords)
        inside |= (x >= 0) & (x < nx) & (y >= 0) & (y < ny)
    return inside


def _contains_serial(
    ra,
    dec,
    map_paths: Sequence[Path | str],
    *,
    stamp_arcmin: float,
    nan_max_frac: float,
    zero_max_frac: float,
) -> np.ndarray:
    coords = SkyCoord(ra=ra, dec=dec, unit="deg", frame="icrs")
    n = len(np.atleast_1d(ra))
    good = np.zeros(n, dtype=bool)
    for path in map_paths:
        with fits.open(path) as hdul:
            wcs = WCS(hdul[0].header, naxis=2)
            data = hdul[0].data
            ny, nx = data.shape[-2:]
        x, y = wcs.world_to_pixel(coords)
        in_field = (x >= 0) & (x < nx) & (y >= 0) & (y < ny)
        stamp_pix = _stamp_pix(wcs, stamp_arcmin=stamp_arcmin)
        field_idx = np.flatnonzero(in_field)
        for i in field_idx:
            stamp = Cutout2D(
                data,
                (x[i], y[i]),
                (stamp_pix, stamp_pix),
                wcs=wcs,
                mode="partial",
                fill_value=np.nan,
            ).data
            if stamp.shape != (stamp_pix, stamp_pix):
                continue
            if np.sum(np.isnan(stamp)) > nan_max_frac * stamp.size:
                continue
            if np.sum(stamp == 0) > zero_max_frac * stamp.size:
                continue
            good[i] = True
    return good


def _contains_chunk(payload):
    ra, dec, map_paths, stamp_arcmin, nan_max_frac, zero_max_frac = payload
    return _contains_serial(
        ra,
        dec,
        map_paths,
        stamp_arcmin=stamp_arcmin,
        nan_max_frac=nan_max_frac,
        zero_max_frac=zero_max_frac,
    )


def contains(
    ra,
    dec,
    *,
    maps: Sequence[Path | str],
    stamp_arcmin: float,
    nan_max_frac: float,
    zero_max_frac: float,
    n_proc: int = 1,
) -> np.ndarray:
    """True if a stamp is fully shaped and not mostly NaN or zero."""
    paths = [str(p) for p in _resolve_maps(maps)]
    ra = np.asarray(ra, dtype=float)
    dec = np.asarray(dec, dtype=float)
    n = ra.size
    n_proc = max(1, int(n_proc))
    if n_proc == 1 or n <= 1:
        return _contains_serial(
            ra,
            dec,
            paths,
            stamp_arcmin=stamp_arcmin,
            nan_max_frac=nan_max_frac,
            zero_max_frac=zero_max_frac,
        )
    n_split = min(n_proc, n)
    slices = [s for s in np.array_split(np.arange(n), n_split) if s.size]
    tasks = [
        (ra[sl], dec[sl], paths, stamp_arcmin, nan_max_frac, zero_max_frac)
        for sl in slices
    ]
    ctx = mp.get_context("spawn")
    pool = ctx.Pool(len(tasks), initializer=pdeathsig)
    try:
        parts = list(pool.imap(_contains_chunk, tasks))
    finally:
        pool.terminate()
        pool.join()
    good = np.zeros(n, dtype=bool)
    for sl, part in zip(slices, parts, strict=True):
        good[sl] = part
    return good
