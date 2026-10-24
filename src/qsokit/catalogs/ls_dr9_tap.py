"""Coordinate-selected, nearest primary LS DR9 tractor photometry.

Network I/O lives in datalab.tap_csv; inject ``tap(query) -> DataFrame`` for
offline use. The default client still checks that the CSV starts with
``ls_id``. Unmatched sources remain present and LS identities never pass
through floating point.
"""

from __future__ import annotations

import operator

import numpy as np
import pandas as pd
from astropy.coordinates import SkyCoord

from qsokit.catalogs.datalab import box_clause, invoke_tap, tap_csv
from qsokit.errors import ContractError
from qsokit.table import SourceTable

TRACTOR_COLUMNS = (
    "ls_id",
    "release",
    "ra",
    "dec",
    "type",
    "ebv",
    "flux_g",
    "flux_r",
    "flux_z",
    "flux_ivar_g",
    "flux_ivar_r",
    "flux_ivar_z",
    "flux_w1",
    "flux_w2",
    "flux_w3",
    "flux_w4",
    "flux_ivar_w1",
    "flux_ivar_w2",
    "flux_ivar_w3",
    "flux_ivar_w4",
    "brick_primary",
)
_INTEGER_COLUMNS = frozenset({"ls_id", "release", "brick_primary"})


def _search_box(ra, dec, half):
    if abs(dec) + half >= 89.9:
        # box_clause clips its poleward declination at 89.9 degrees.
        # Use an all-RA strip in that cap so real neighbors cannot be missed.
        return (
            f"(dec BETWEEN {max(-90.0, dec - half):.8f} "
            f"AND {min(90.0, dec + half):.8f})"
        )
    return box_clause(ra, dec, half)


def query_ls_dr9(sources, *, radius_arcsec=1.0, tap=tap_csv, chunk=200):
    """Return one aligned row per source, including ``matched=False`` misses.

    ``sources`` is a DataFrame or SourceTable with source_id, ra, dec (degrees).
    Matching is spherical and inclusive of the radius; duplicate positions with
    different identities are allowed. Candidate ordering is stable by LS ID.
    Returned ra/dec are catalog coordinates, not the input coordinates.
    ``ls_id``/release use nullable integer dtype, including unmatched rows.
    """
    if not np.isfinite(radius_arcsec) or radius_arcsec <= 0:
        raise ContractError("radius_arcsec must be finite and > 0")
    try:
        size = operator.index(chunk)
    except TypeError as exc:
        raise ContractError("chunk must be a positive integer") from exc
    if isinstance(chunk, bool) or size <= 0:
        raise ContractError("chunk must be a positive integer")
    frame = (
        sources.frame
        if isinstance(sources, SourceTable)
        else SourceTable(sources).frame
    )
    missing = {"ra", "dec"} - set(frame.columns)
    if missing:
        raise ContractError(f"sources missing coordinate columns: {sorted(missing)}")
    try:
        ra, dec = frame["ra"].to_numpy(float), frame["dec"].to_numpy(float)
    except (TypeError, ValueError) as exc:
        raise ContractError("source ra/dec must be numeric degrees") from exc
    if not (
        np.isfinite(ra).all() and np.isfinite(dec).all() and (np.abs(dec) <= 90).all()
    ):
        raise ContractError("source ra/dec must be finite with -90 <= dec <= 90")
    coordinates = SkyCoord(ra=ra, dec=dec, unit="deg")
    result = pd.DataFrame({"source_id": frame["source_id"].tolist()})
    ra = coordinates.ra.deg
    result["matched"] = False
    result["separation_arcsec"] = np.nan
    for name in TRACTOR_COLUMNS:
        if name in _INTEGER_COLUMNS:
            result[name] = pd.array([None] * len(frame), dtype="Int64")
        elif name == "type":
            result[name] = pd.Series([None] * len(frame), dtype=object)
        else:
            result[name] = np.nan
    # box_clause prints six decimals. Pad the candidate query slightly; the
    # exact spherical radius is applied after matching, never padded.
    half = float(radius_arcsec) / 3600.0 + 1e-6
    for start in range(0, len(frame), size):
        stop = min(start + size, len(frame))
        boxes = [
            _search_box(float(ra[i]), float(dec[i]), half) for i in range(start, stop)
        ]
        query = (
            f"SELECT {', '.join(TRACTOR_COLUMNS)} FROM ls_dr9.tractor "
            "WHERE brick_primary=1 AND (" + " OR ".join(boxes) + ")"
        )
        candidates = invoke_tap(tap, query)
        missing = set(TRACTOR_COLUMNS) - set(candidates.columns)
        if missing:
            raise ContractError(
                f"LS DR9 TAP response missing columns: {sorted(missing)}"
            )
        candidates = candidates.loc[candidates["brick_primary"] == 1]
        if candidates.empty:
            continue
        if any(
            not isinstance(value, (int, np.integer)) for value in candidates["ls_id"]
        ):
            raise ContractError("LS DR9 ls_id must be integer, never floating point")
        candidates = candidates.sort_values("ls_id", kind="stable").reset_index(
            drop=True
        )
        catalog = SkyCoord(
            ra=candidates["ra"].to_numpy(float),
            dec=candidates["dec"].to_numpy(float),
            unit="deg",
        )
        nearest, separation, _ = coordinates[start:stop].match_to_catalog_sky(catalog)
        for local in range(stop - start):
            if separation[local].arcsec > radius_arcsec:
                continue
            dest, src = start + local, int(nearest[local])
            result.at[dest, "matched"] = True
            result.at[dest, "separation_arcsec"] = float(separation[local].arcsec)
            for name in TRACTOR_COLUMNS:
                result.at[dest, name] = candidates[name].iloc[src]
    return result
