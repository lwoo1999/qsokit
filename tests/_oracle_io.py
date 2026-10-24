"""Chunked parquet writes as a loop of ``write_parquet_atomic``.

One ``iloc`` slice and one atomic write per :func:`qsokit.io.chunk_bounds`
window. ``write_parquet_chunks`` must read back equal to this loop. Do not
delete this module: the equivalence test and the benchmark both call it.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from qsokit.io import chunk_bounds, write_parquet_atomic


def write_parquet_chunks_per_slice(
    directory: Path,
    frame: pd.DataFrame,
    *,
    chunk_size: int,
    prefix: str = "chunk",
) -> list[Path]:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for index, (start, stop) in enumerate(chunk_bounds(len(frame), chunk_size)):
        path = directory / f"{prefix}_{index:05d}.parquet"
        write_parquet_atomic(path, frame.iloc[start:stop])
        paths.append(path)
    return paths
