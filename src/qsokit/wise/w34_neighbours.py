"""Resumable LS DR9 neighbour catalogue for one unWISE tile.

Two Data Lab queries, both through ``qsokit.catalogs.datalab.tap_csv``:

- outer: ``brick_primary`` sources with W1 SNR >= 5 in the tile box plus a
  60 arcsec margin (neighbour model beyond 0.5 FWHM);
- inner: every ``brick_primary`` source in a 6 arcsec box of each parent
  (blend partners; W1-faint partners are kept).

Writes ``<root>/neighbours/<tile>.parquet`` (column ``set`` = outer/inner)
and ``<tile>.done``. A failure is appended to ``failed.jsonl`` and retried
on the next call. Pass ``tap=`` to inject ``tap(query) -> DataFrame``; tests
do not contact Data Lab. A callable that declares ``first_column`` is given
``ls_id``, matching the LS DR9 entry point.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import pandas as pd

from qsokit.catalogs.datalab import TapFn, box_clause, invoke_tap, tap_csv

TILE_HALF_DEG = 0.782 + 60.0 / 3600.0
INNER_DEG = 6.0 / 3600.0
_COLUMNS = "ls_id, ra, dec, type, flux_w1, flux_ivar_w1"

Tap = TapFn


def _outer_query(tra: float, tdec: float) -> str:
    box = box_clause(tra, tdec, TILE_HALF_DEG)
    return (
        f"SELECT {_COLUMNS} FROM ls_dr9.tractor WHERE brick_primary=1 AND "
        f"flux_w1*sqrt(flux_ivar_w1) >= 5 AND {box}"
    )


def _inner_query(parents: pd.DataFrame) -> str:
    boxes = " OR ".join(
        box_clause(row.ra, row.dec, INNER_DEG) for row in parents.itertuples()
    )
    return f"SELECT {_COLUMNS} FROM ls_dr9.tractor WHERE brick_primary=1 AND ({boxes})"


def fetch_tile(
    root: Path,
    tile: str,
    tra: float,
    tdec: float,
    parents: pd.DataFrame,
    *,
    tap: Tap = tap_csv,
) -> dict:
    """Query neighbours for one tile. ``tap(query)`` returns a DataFrame."""
    root = Path(root)
    out = root / "neighbours" / f"{tile}.parquet"
    done = out.with_suffix(".done")
    if done.is_file():
        return {"tile": tile, "status": "cached"}
    out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    try:
        outer = invoke_tap(tap, _outer_query(tra, tdec))
        t1 = time.time()
        inner_parts = []
        for lo in range(0, len(parents), 200):
            chunk = parents.iloc[lo : lo + 200]
            inner_parts.append(invoke_tap(tap, _inner_query(chunk)))
        inner = pd.concat(inner_parts, ignore_index=True).drop_duplicates("ls_id")
    except Exception as exc:
        rec = {
            "tile": tile,
            "status": "failed",
            "error": str(exc)[:300],
            "utc": time.strftime("%FT%TZ", time.gmtime()),
        }
        with (root / "neighbours" / "failed.jsonl").open("a") as fh:
            fh.write(json.dumps(rec) + "\n")
        return rec
    frame = pd.concat(
        [outer.assign(**{"set": "outer"}), inner.assign(**{"set": "inner"})],
        ignore_index=True,
    )
    frame.to_parquet(out, index=False)
    rec = {
        "tile": tile,
        "status": "done",
        "n_outer": len(outer),
        "n_inner": len(inner),
        "n_parents": len(parents),
        "outer_s": round(t1 - t0, 1),
        "inner_s": round(time.time() - t1, 1),
    }
    done.write_text(json.dumps(rec))
    return rec
