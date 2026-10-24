"""FIRST 2″ and VLASS 3″ SNR≥5 radio-quiet filters.

SDSS uses DR16Q ``FIRST_MATCHED==0`` in the parent table; DESI has no such
flag and must call ``apply_first_rq_filter``. Both surveys use VLASS.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from astropy.coordinates import SkyCoord
from astropy.io import fits

_COORD_CACHE: dict[tuple, SkyCoord] = {}


def clear_catalog_cache() -> None:
    _COORD_CACHE.clear()


def _as_skycoord(ra, dec) -> SkyCoord:
    return SkyCoord(ra=ra, dec=dec, unit="deg", frame="icrs")


def _load_coords(
    path: Path,
    *,
    ra_col: str = "RA",
    dec_col: str = "DEC",
    snr_col: str | None = None,
    snr_min: float | None = None,
) -> SkyCoord:
    # The SNR cut is part of the key: callers with other thresholds must not
    # get coordinates filtered at someone else's threshold.
    key = (str(path.resolve()), ra_col, dec_col, snr_col, snr_min)
    cached = _COORD_CACHE.get(key)
    if cached is not None:
        return cached
    if not path.is_file():
        raise FileNotFoundError(f"radio catalog not found: {path}")
    with fits.open(path, memmap=True) as hdul:
        data = hdul[1].data
        ra = np.asarray(data[ra_col], dtype=float)
        dec = np.asarray(data[dec_col], dtype=float)
        if snr_col is not None:
            keep = np.asarray(data[snr_col], dtype=float) >= float(snr_min)
            ra, dec = ra[keep], dec[keep]
        coords = _as_skycoord(ra, dec)
    _COORD_CACHE[key] = coords
    return coords


def _is_quiet(ra, dec, catalog: SkyCoord, radius_arcsec: float) -> np.ndarray:
    n = len(np.atleast_1d(ra))
    if len(catalog) == 0:
        return np.ones(n, dtype=bool)
    _, d2d, _ = _as_skycoord(ra, dec).match_to_catalog_sky(catalog)
    return np.asarray(d2d.arcsec >= radius_arcsec)


def apply_first_rq_filter(
    ra, dec, *, catalog_path: Path, radius_arcsec: float
) -> np.ndarray:
    """True = no FIRST counterpart within 2″ (DR16Q FIRST_MATCHED convention)."""
    path = Path(catalog_path)
    catalog = _load_coords(path)
    return _is_quiet(ra, dec, catalog, radius_arcsec)


def apply_vlass_rq_filter(
    ra, dec, *, catalog_path: Path, radius_arcsec: float, snr_min: float
) -> np.ndarray:
    """True = no VLASS counterpart within 3″ with SNR≥5."""
    path = Path(catalog_path)
    catalog = _load_coords(path, snr_col="SNR", snr_min=snr_min)
    return _is_quiet(ra, dec, catalog, radius_arcsec)
