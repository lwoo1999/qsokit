"""unWISE forced-PSF photometry from the SDSS-prior catalog (NERSC sdss-dr13-phot).

One ``phot-<coadd_id>.fits`` per unWISE tile (~15 MB, ~65-75k rows). The same
object can appear in several tiles (tile margins); duplicates are resolved by
smallest separation at assembly time. Negative nanomaggies are real forced-fit
results and are preserved.

Tile neighbors are derived from atlas sky positions, never from coadd_id
string math: the RRRR[pm]DDD encoding is only approximate.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.table import Table

from qsokit.constants import (
    SDSSWISE_ATLAS_NAME,
    SDSSWISE_NEIGHBOR_MAX_DEG,
    SDSSWISE_NERSC_BASE,
    SDSSWISE_NMGY_TO_JY,
)
from qsokit.wise.tiles import _fetch

BANDS = ("w1", "w2", "w3", "w4")
BAND_COLUMNS = (
    "nanomaggies",
    "nanomaggies_ivar",
    "mag",
    "mag_err",
    "prochi2",
    "pronpix",
    "profracflux",
    "proflux",
    "npix",
    "pronexp",
)
QUALITY_COLUMNS = ("objid", "pointsource", "treated_as_pointsource")
READ_COLUMNS = [
    "ra",
    "dec",
    "coadd_id",
    *QUALITY_COLUMNS,
    *[f"{band}_{col}" for band in BANDS for col in BAND_COLUMNS],
]


def phot_atlas_url() -> str:
    return f"{SDSSWISE_NERSC_BASE}/{SDSSWISE_ATLAS_NAME}"


def phot_tile_url(coadd_id: str) -> str:
    return f"{SDSSWISE_NERSC_BASE}/sdss-dr13-phot/phot-{coadd_id}.fits"


def fetch_atlas(dest_dir) -> Path:
    dest = Path(dest_dir) / SDSSWISE_ATLAS_NAME
    _fetch(phot_atlas_url(), dest)
    return dest


def _clean_ids(values) -> np.ndarray:
    return np.array(
        [
            (x.decode() if isinstance(x, (bytes, np.bytes_)) else str(x)).strip()
            for x in values
        ]
    )


def load_atlas(path) -> Table:
    atlas = Table.read(Path(path), hdu=1)
    out = Table()
    out["coadd_id"] = _clean_ids(atlas["coadd_id"])
    out["ra"] = np.asarray(atlas["ra"], dtype=float)
    out["dec"] = np.asarray(atlas["dec"], dtype=float)
    return out


def _atlas_arrays(atlas) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return (
        _clean_ids(atlas["coadd_id"]),
        np.asarray(atlas["ra"], dtype=float),
        np.asarray(atlas["dec"], dtype=float),
    )


def assign_phot_tiles(ra, dec, atlas) -> tuple[np.ndarray, np.ndarray]:
    """Nearest tile center per target. Returns (coadd_id, separation in deg)."""
    tile_ids, tile_ra, tile_dec = _atlas_arrays(atlas)
    tiles = SkyCoord(tile_ra * u.deg, tile_dec * u.deg)
    coords = SkyCoord(
        np.asarray(ra, dtype=float) * u.deg, np.asarray(dec, dtype=float) * u.deg
    )
    idx, sep2d, _ = coords.match_to_catalog_sky(tiles)
    return tile_ids[idx], sep2d.deg


def neighbor_tiles(
    coadd_id: str,
    atlas,
    *,
    max_deg: float = SDSSWISE_NEIGHBOR_MAX_DEG,
    n_max: int = 8,
) -> list[str]:
    """Other tiles within ``max_deg`` of this tile's center, nearest first."""
    tile_ids, tile_ra, tile_dec = _atlas_arrays(atlas)
    hit = np.nonzero(tile_ids == str(coadd_id))[0]
    if hit.size != 1:
        raise KeyError(f"coadd_id {coadd_id!r} not in atlas")
    center = SkyCoord(tile_ra[hit[0]] * u.deg, tile_dec[hit[0]] * u.deg)
    others = SkyCoord(tile_ra * u.deg, tile_dec * u.deg)
    sep = center.separation(others).deg
    order = np.argsort(sep, kind="stable")
    out = []
    for i in order:
        if i == hit[0] or sep[i] > max_deg:
            continue
        out.append(str(tile_ids[i]))
        if len(out) >= n_max:
            break
    return out


def nmgy_to_jy(nmgy):
    """Catalog nanomaggies to Jy (1 nmgy = 3.631e-6 Jy). Raw identity only."""
    return np.asarray(nmgy, dtype=float) * SDSSWISE_NMGY_TO_JY


def ivar_to_sigma_nmgy(ivar):
    ivar = np.asarray(ivar, dtype=float)
    sigma = np.full(ivar.shape, np.nan)
    ok = ivar > 0
    sigma[ok] = 1.0 / np.sqrt(ivar[ok])
    return sigma


def ensure_tile_phot(coadd_id: str, dest_dir) -> Path:
    """Resumable download of one phot-<coadd_id>.fits; verifies the HDU opens."""
    dest = Path(dest_dir) / f"phot-{coadd_id}.fits"
    if dest.is_file() and dest.stat().st_size > 0:
        try:
            with fits.open(dest, memmap=True) as hdul:
                _ = hdul[1].header["NAXIS2"]
            return dest
        except (OSError, IndexError, KeyError):
            dest.unlink()
    _fetch(phot_tile_url(coadd_id), dest)
    with fits.open(dest, memmap=True) as hdul:
        _ = hdul[1].header["NAXIS2"]
    return dest


def read_tile_phot(fits_path) -> Table:
    with fits.open(Path(fits_path), memmap=True) as hdul:
        data = hdul[1].data
        cols = {name: np.asarray(data[name]) for name in READ_COLUMNS}
    table = Table(cols)
    table["coadd_id"] = _clean_ids(table["coadd_id"])
    return table


def extract_sources_from_tilephot(
    fits_path, ra, dec, radius_arcsec: float = 2.0
) -> tuple[Table, np.ndarray]:
    """Best catalog match (smallest sep within radius) per target.

    Returns (matches, unmatched_target_indices). ``matches`` carries
    ``target_index`` (row into ra/dec), ``sep_arcsec``, quality columns and all
    raw w1-w4 columns, unconverted. Negative nanomaggies are kept as-is.
    """
    target_ra = np.asarray(ra, dtype=float)
    target_dec = np.asarray(dec, dtype=float)
    cat = read_tile_phot(fits_path)
    targets = SkyCoord(target_ra * u.deg, target_dec * u.deg)
    catalog = SkyCoord(
        np.asarray(cat["ra"], dtype=float) * u.deg,
        np.asarray(cat["dec"], dtype=float) * u.deg,
    )
    idx, sep2d, _ = targets.match_to_catalog_sky(catalog)
    ok = sep2d.arcsec <= radius_arcsec
    unmatched = np.nonzero(~ok)[0]
    hit = np.nonzero(ok)[0]
    matches = Table()
    matches["target_index"] = hit.astype(np.int64)
    matches["sep_arcsec"] = sep2d.arcsec[ok]
    for name in READ_COLUMNS:
        if name in ("ra", "dec"):
            matches[f"phot_{name}"] = np.asarray(cat[name])[idx[ok]]
        else:
            matches[name] = cat[name][idx[ok]]
    return matches, unmatched


def dedupe_matches(matches: pd.DataFrame) -> pd.DataFrame:
    """One row per source_id: smallest sep_arcsec wins (tile-margin duplicates)."""
    if matches.empty:
        return matches
    ordered = matches.sort_values(["source_id", "sep_arcsec"], kind="stable")
    return ordered.drop_duplicates("source_id", keep="first").reset_index(drop=True)


def matches_to_long(matches: pd.DataFrame) -> pd.DataFrame:
    """Wide per-tile matches to long (source_id, band) rows.

    fnu_jy/sigma_jy use the raw nmgy identity; mag/mag_err stay on the
    catalog's Vega scale, unconverted. No rows are fabricated: sources with no
    match simply do not appear.
    """
    frames = []
    for band in BANDS:
        flux = matches[f"{band}_nanomaggies"].to_numpy(dtype=float)
        ivar = matches[f"{band}_nanomaggies_ivar"].to_numpy(dtype=float)
        frames.append(
            pd.DataFrame(
                {
                    "source_id": matches["source_id"].to_numpy(),
                    "band": band,
                    "fnu_jy": nmgy_to_jy(flux),
                    "sigma_jy": nmgy_to_jy(ivar_to_sigma_nmgy(ivar)),
                    "flux_nmgy": flux,
                    "ivar_nmgy": ivar,
                    "mag": matches[f"{band}_mag"].to_numpy(dtype=float),
                    "mag_err": matches[f"{band}_mag_err"].to_numpy(dtype=float),
                    "prochi2": matches[f"{band}_prochi2"].to_numpy(dtype=float),
                    "pronpix": matches[f"{band}_pronpix"].to_numpy(dtype=float),
                    "profracflux": matches[f"{band}_profracflux"].to_numpy(dtype=float),
                    "npix": matches[f"{band}_npix"].to_numpy(dtype=float),
                    "tile": matches["tile"].to_numpy(),
                    "sep_arcsec": matches["sep_arcsec"].to_numpy(dtype=float),
                }
            )
        )
    return pd.concat(frames, ignore_index=True)
