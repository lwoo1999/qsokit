"""Median over axis 0 of the finite members, equal bit for bit to
``np.ma.median(np.ma.masked_invalid(values), axis=0)`` for ``ndim >= 2``.

``np.ma.median`` argsorts the whole array with masked entries filled by +inf,
takes the two middle unmasked values, sums them along the axis and halves the
sum. This module does the same arithmetic without the masked-array layer.
The argsort is replaced by a plain sort when no negative zero is present:
values that compare equal are then identical bits, so the order of ties does
not matter.
"""

from __future__ import annotations

import numpy as np


def median_axis0_finite(values) -> tuple[np.ndarray, np.ndarray]:
    """``(median, empty)``: ``empty`` marks positions with no finite member;
    their median is NaN."""
    v = np.asarray(values, dtype=float)
    if v.ndim < 2:
        raise ValueError("median_axis0_finite needs ndim >= 2")
    if v.shape[0] == 0:
        return np.full(v.shape[1:], np.nan), np.ones(v.shape[1:], dtype=bool)
    finite = np.isfinite(v)
    filled = np.where(finite, v, np.inf)
    if np.signbit(filled[filled == 0]).any():
        ordered = np.take_along_axis(filled, filled.argsort(axis=0), axis=0)
    else:
        ordered = np.sort(filled, axis=0)
    counts = finite.sum(axis=0, keepdims=True)
    high = counts // 2
    low = np.where(counts % 2 == 1, high, high - 1)
    empty = counts[0] == 0
    pair = np.take_along_axis(
        ordered, np.concatenate([np.maximum(low, 0), high], axis=0), axis=0
    )
    pair[:, empty] = 0.0
    out = pair.sum(axis=0)
    np.true_divide(out, 2.0, out=out)
    out[empty] = np.nan
    return out, empty
