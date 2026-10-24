"""Picklable workers for bench/runtime.py. Imported by name, not via __main__."""

from __future__ import annotations

import numpy as np


def touch(_index: int) -> int:
    return _index


def summarize_array(array: np.ndarray) -> tuple:
    """Reduction used to prove the worker saw the same buffer."""
    flat = array.reshape(-1)
    nan = int(np.isnan(flat).sum()) if flat.dtype.kind == "f" else 0
    first = flat[0] if flat.size else None
    return (array.shape, str(array.dtype), nan, float(np.nansum(flat)), first)


def summarize_shared(handle) -> tuple:
    """Same reduction, through a SharedArray handle rather than a pickled array."""
    return summarize_array(handle.array())
