"""Equal-n binning. The mask is required so 'bin then intersect' is untypable."""

from __future__ import annotations

import numpy as np

from qsokit.errors import ContractError
from qsokit.table import SourceTable


def bin_equal_n(
    table: SourceTable,
    *,
    mask: np.ndarray,
    key: str,
    n_bins: int,
) -> np.ndarray:
    """Assign ``0 .. n_bins-1`` on the masked subset; unmasked rows get ``-1``.

    Bin membership is computed **only** on ``mask``. There is no full-sample
    overload: omitting ``mask`` is a TypeError. Sizes of occupied bins differ
    by at most one.
    """
    if n_bins < 1:
        raise ContractError(f"n_bins must be >= 1, got {n_bins}")
    mask = np.asarray(mask)
    if mask.shape != (len(table),) or mask.dtype != bool:
        raise ContractError(
            f"mask must be bool array of length {len(table)}, "
            f"got shape={mask.shape} dtype={mask.dtype}"
        )
    out = np.full(len(table), -1, dtype=np.int32)
    idx = np.flatnonzero(mask)
    if idx.size == 0:
        return out
    values = np.asarray(table.column(key)[idx], dtype=float)
    if not np.isfinite(values).all():
        raise ContractError(f"{key!r} has non-finite values on the masked rows")
    order = np.argsort(values, kind="mergesort")
    n = idx.size
    ranks = np.empty(n, dtype=np.int32)
    ranks[order] = np.arange(n, dtype=np.int32)
    out[idx] = np.minimum(n_bins - 1, (ranks * n_bins) // n)
    return out
