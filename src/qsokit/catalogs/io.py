"""Read FITS catalogs with case-insensitive column names."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.table import Table

from qsokit.errors import ContractError


def open_table(path: Path):
    """Memmap a FITS binary table when possible."""
    path = Path(path)
    try:
        hdul = fits.open(path, memmap=True)
        return hdul[1].data, hdul
    except Exception:
        return Table.read(path), None


def col(rec, *names):
    """Return the first matching column (case-insensitive)."""
    fields = getattr(rec, "dtype", None)
    field_names = fields.names if fields is not None and fields.names else None
    if field_names is None:
        field_names = list(rec.colnames)
    lookup = {n.lower(): n for n in field_names}
    for name in names:
        if name in field_names:
            return rec[name]
        key = lookup.get(name.lower())
        if key is not None:
            return rec[key]
    raise ContractError(f"missing column {names}; have {list(field_names)[:20]}")


def as_array(rec, *names, dtype=float) -> np.ndarray:
    return np.asarray(col(rec, *names), dtype=dtype)
