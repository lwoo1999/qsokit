"""Covering-tile assignment for the W3/W4 forced photometry (fix of the nearest-centre assignment, 2026-09-24).

The original parent -> tile map (``parent_tiles.parquet``) took the tile with the nearest centre. unWISE tiles
are TAN projections, so near tile corners the nearest-centre tile need not contain the source; those parents were
measured as no_coverage although a neighbouring cached tile covers them.

Rule (deterministic; geometry and valid coverage only -- never flux, SNR or agreement with any catalogue):
  1. keep the nearest-centre tile if the source lies at least EDGE_MIN_PX from its edge  -> "nearest_interior"
  2. else, among cached candidate tiles (nearest centres first) where the source is at least EDGE_MIN_PX from the
     edge AND the centre pixel has valid coverage, take the largest edge distance (ties: tile id)
                                                                                -> "reassigned_covering_interior"
  3. else keep the nearest-centre tile                                            -> "no_interior_covering_tile"
Masked centre pixels in an interior position are NOT reassigned or relaxed here: the measurement records them as
no_coverage with reason "centre_pixel_masked", distinct from absent coverage, and never as an upper limit.
SourceId is preserved; one row per parent.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable

import numpy as np
import pandas as pd

from qsokit.wise.w34_forced import STAMP_HALF

EDGE_MIN_PX = STAMP_HALF
KEEP = "nearest_interior"
MOVED = "reassigned_covering_interior"
NONE = "no_interior_covering_tile"
INNER_CARRY_ARCSEC = 6.0


def edge_distance(wcs, shape, ra, dec):
    """Pixel position and distance (px) to the nearest tile edge; negative outside."""
    x, y = wcs.all_world2pix(np.atleast_1d(ra), np.atleast_1d(dec), 0)
    ny, nx = shape
    return x, y, np.minimum.reduce([x, y, nx - 1 - x, ny - 1 - y])


def assign_covering_tiles(
    parents: pd.DataFrame,
    tile_geom: Callable,
    centre_valid: Callable,
    candidates: Callable[[float, float], Iterable[str]],
) -> pd.DataFrame:
    """parents: source_id, ra, dec, tile (nearest centre). Returns source_id, tile, tile_nearest, assign_reason,
    edge_px (in the chosen tile).

    tile_geom(tile) -> (wcs, (ny, nx)) or None if not cached; centre_valid(tile, x, y) -> bool;
    candidates(ra, dec) -> cached tile ids ordered by centre distance.
    """
    out = []
    for tile, g in parents.groupby("tile", sort=True):
        geom = tile_geom(tile)
        if geom is None:
            e = np.full(len(g), -np.inf)
        else:
            _, _, e = edge_distance(geom[0], geom[1], g.ra.values, g.dec.values)
        for r, ed in zip(g.itertuples(index=False), e):
            rec = {
                "source_id": r.source_id,
                "tile": tile,
                "tile_nearest": tile,
                "assign_reason": KEEP,
                "edge_px": float(ed),
            }
            if not ed >= EDGE_MIN_PX:
                best = None
                for t in candidates(r.ra, r.dec):
                    if t == tile:
                        continue
                    gg = tile_geom(t)
                    if gg is None:
                        continue
                    x, y, et = edge_distance(gg[0], gg[1], r.ra, r.dec)
                    if et[0] >= EDGE_MIN_PX and centre_valid(
                        t, float(x[0]), float(y[0])
                    ):
                        key = (-float(et[0]), t)
                        if best is None or key < best[0]:
                            best = (key, t, float(et[0]))
                if best is None:
                    rec["assign_reason"] = NONE
                else:
                    rec.update(tile=best[1], assign_reason=MOVED, edge_px=best[2])
            out.append(rec)
    d = pd.DataFrame(
        out, columns=["source_id", "tile", "tile_nearest", "assign_reason", "edge_px"]
    )
    if d.source_id.duplicated().any():
        raise ValueError("duplicate SourceId in tile assignment")
    return d


def neighbours_with_moved(
    nb: pd.DataFrame, parents: pd.DataFrame, load_nb: Callable[[str], pd.DataFrame]
) -> pd.DataFrame:
    """Neighbour table of a tile plus the 'inner' (<=6" blend-partner) rows of parents moved INTO it.

    The LS inner query was made per parent in its nearest-centre tile, so a moved parent's partners live in that
    tile's file. The new tile's 'outer' set (tile box + 60" margin) already covers a source >= EDGE_MIN_PX inside it.
    Rows are deduplicated by (ls_id, set).
    """
    if "assign_reason" not in parents or not (parents.assign_reason == MOVED).any():
        return nb
    add = []
    for old, g in parents[parents.assign_reason == MOVED].groupby("tile_nearest"):
        o = load_nb(old)
        o = o[o["set"] == "inner"]
        if o.empty:  # an empty neighbour file has object dtypes; concatenating it would make ls_id object (quadratic isin)
            continue
        cosd = np.cos(np.radians(g.dec.values))[None, :]
        dd = (
            np.hypot(
                (o.ra.values[:, None] - g.ra.values[None, :]) * cosd,
                o.dec.values[:, None] - g.dec.values[None, :],
            )
            * 3600
        )
        add.append(o[(dd <= INNER_CARRY_ARCSEC * np.sqrt(2)).any(axis=1)])
    if not add:
        return nb
    out = (
        pd.concat([nb, *add], ignore_index=True)
        .drop_duplicates(["ls_id", "set"])
        .reset_index(drop=True)
    )
    if (
        nb.empty
    ):  # receiving tile itself has no LS rows: take dtypes from the carried partners
        return out.astype({c: a.dtypes[c] for a in add[:1] for c in a.columns})
    return out.astype(nb.dtypes.to_dict())
