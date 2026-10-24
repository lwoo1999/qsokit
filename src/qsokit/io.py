"""Atomic writers and chunk bounds.

``write_json_atomic`` writes a temp file, fsyncs it and ``os.replace``s it
into place. ``write_text_atomic`` follows the same protocol for a text
payload.
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import pandas as pd

from qsokit.errors import ContractError


def chunk_bounds(n: int, chunk_size: int) -> list[tuple[int, int]]:
    size = int(chunk_size)
    if size <= 0:
        raise ContractError("chunk_size must be > 0")
    n = int(n)
    return [(i, min(i + size, n)) for i in range(0, n, size)]


def write_parquet_atomic(path: Path, frame: pd.DataFrame) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        frame.to_parquet(tmp, index=False)
        os.replace(tmp, path)
    except Exception:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def write_parquet_chunks(
    directory: Path,
    frame: pd.DataFrame,
    *,
    chunk_size: int,
    prefix: str = "chunk",
) -> list[Path]:
    """Write row chunks of ``frame``.

    One Arrow conversion, then a file per :func:`chunk_bounds` slice. Each
    file reads back equal to ``write_parquet_atomic`` of that ``iloc`` slice:
    same columns, dtypes, row order and NaN positions. Parquet metadata bytes
    are not required to match.
    """
    import pyarrow as pa
    import pyarrow.parquet as pq

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pandas(frame, preserve_index=False)
    paths: list[Path] = []
    for index, (start, stop) in enumerate(chunk_bounds(table.num_rows, chunk_size)):
        path = directory / f"{prefix}_{index:05d}.parquet"
        tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
        try:
            pq.write_table(table.slice(start, stop - start), tmp)
            os.replace(tmp, path)
        except Exception:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
            raise
        paths.append(path)
    return paths


def write_json_atomic(path: Path, rec: dict) -> None:
    """Temp file in the same directory, fsync, then os.replace."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(rec, indent=2, default=str) + "\n"
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=str(path.parent),
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def write_text_atomic(path: Path, text: str) -> None:
    """Temp file in the same directory, fsync, then os.replace.

    ``text`` is written as given. No newline is added.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=str(path.parent),
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


__all__ = [
    "chunk_bounds",
    "write_json_atomic",
    "write_parquet_atomic",
    "write_parquet_chunks",
    "write_text_atomic",
]
