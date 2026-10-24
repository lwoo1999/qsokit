"""Paired timings for the runtime hot paths.

Run from the repository root:

    ./.venv/bin/python bench/runtime.py

No extra dependencies. Five measured repeats, median reported. One warmup
repeat is not included. Stdout of both loggers goes to os.devnull, so the
terminal is not the bottleneck and both still pay for print(flush=True).

The old log body and the old per-slice parquet loop live in tests/_oracle_*.py.
SharedArray is timed by passing the handle, not shared.array(): the numpy
view would be pickled and the number would not be the shared-memory path.
"""

from __future__ import annotations

import os
import platform
import shutil
import statistics
import sys
import tempfile
import time
import warnings
from pathlib import Path

# `python bench/runtime.py` puts bench/ on sys.path, so the worker module
# imports as `_work` in the parent and in forked children.
import _work
import numpy as np
import pandas as pd

from qsokit.io import chunk_bounds, write_parquet_chunks
from qsokit.parallel import SharedArray, fork_pool
from qsokit.rundir import RunDir

ROOT = Path(__file__).resolve().parents[1]

warnings.filterwarnings(
    "ignore",
    message=r"This process \(.*\) is multi-threaded",
    category=DeprecationWarning,
)

REPEATS = 5
PARENT_ROWS = 2_100_000
PARENT_COLS = 8
FIT_ROWS = 83_000
FIT_COLS = 12
CHUNK_SIZE = 2_000
LOG_LINES = 20_000
POOL_WORKERS = 2


def median(samples: list[float]) -> float:
    return float(statistics.median(samples))


def time_call(fn, *, repeats: int = REPEATS) -> float:
    fn()
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        samples.append(time.perf_counter() - start)
    return median(samples)


def _devnull():
    return open(os.devnull, "w", encoding="utf-8")


def bench_fork_startup() -> float:
    def once():
        with fork_pool(POOL_WORKERS) as pool:
            assert pool.map(_work.touch, [0, 1]) == [0, 1]

    return time_call(once)


def bench_pickle_array(array: np.ndarray) -> float:
    def once():
        with fork_pool(POOL_WORKERS) as pool:
            got = pool.map(_work.summarize_array, [array, array])
        assert got[0][0] == array.shape

    return time_call(once)


def bench_shared_create(array: np.ndarray) -> float:
    def once():
        shared = SharedArray(array)
        shared.close()

    return time_call(once)


def bench_shared_map(array: np.ndarray) -> float:
    shared = SharedArray(array)
    try:

        def once():
            with fork_pool(POOL_WORKERS) as pool:
                got = pool.map(_work.summarize_shared, [shared, shared])
            assert got[0][0] == array.shape
            assert got[0][2] == int(np.isnan(array).sum())

        return time_call(once)
    finally:
        shared.close()


def bench_chunk_bounds() -> float:
    def once():
        bounds = chunk_bounds(PARENT_ROWS, CHUNK_SIZE)
        assert bounds[-1][1] == PARENT_ROWS

    return time_call(once)


def _fit_frame() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    data = rng.standard_normal((FIT_ROWS, FIT_COLS))
    data[::100, 0] = np.nan
    columns = [f"c{i}" for i in range(FIT_COLS)]
    return pd.DataFrame(data, columns=columns)


def _same_frames(left: Path, right: Path) -> bool:
    got = sorted(path.name for path in left.glob("*.parquet"))
    exp = sorted(path.name for path in right.glob("*.parquet"))
    if got != exp or not got:
        return False
    for name in got:
        new = pd.read_parquet(left / name)
        old = pd.read_parquet(right / name)
        if list(new.columns) != list(old.columns) or not new.equals(old):
            return False
    return True


def bench_parquet(frame: pd.DataFrame, directory: Path, writer) -> float:
    def once():
        if directory.exists():
            shutil.rmtree(directory)
        writer(directory, frame, chunk_size=CHUNK_SIZE)

    return time_call(once)


def bench_log_old(root: Path, log_line) -> float:
    run = RunDir(root)
    path = run._log_path

    def once():
        for i in range(LOG_LINES):
            log_line(path, f"line {i}")

    return time_call(once)


def bench_log_new(root: Path) -> float:
    run = RunDir(root)

    def once():
        for i in range(LOG_LINES):
            run.log(f"line {i}")

    try:
        return time_call(once)
    finally:
        fh = run._log_fh
        if fh is not None and not fh.closed:
            fh.close()


def _note(label: str) -> None:
    print(label, file=sys.stderr, flush=True)


def main() -> None:
    sys.path.insert(0, str(ROOT))
    from tests._oracle_io import write_parquet_chunks_per_slice
    from tests._oracle_rundir import log_open_each_time

    print(f"python {sys.version.split()[0]} {platform.platform()} {platform.machine()}")
    print(
        f"rows parent={PARENT_ROWS}x{PARENT_COLS} fit={FIT_ROWS}x{FIT_COLS} "
        f"chunk={CHUNK_SIZE} log_lines={LOG_LINES} "
        f"workers={POOL_WORKERS} repeats={REPEATS}"
    )
    array = np.random.default_rng(1).random((PARENT_ROWS, PARENT_COLS))
    array[::1000, 0] = np.nan
    frame = _fit_frame()
    stdout = sys.stdout
    sys.stdout = _devnull()
    try:
        _note("fork_pool")
        fork_s = bench_fork_startup()
        _note("chunk_bounds")
        bounds_s = bench_chunk_bounds()
        _note("pickle array")
        pickle_s = bench_pickle_array(array)
        _note("shared create")
        create_s = bench_shared_create(array)
        _note("shared map")
        shared_s = bench_shared_map(array)
        with tempfile.TemporaryDirectory(prefix="qsokit-bench-") as tmp:
            root = Path(tmp)
            old_dir = root / "parquet-old"
            new_dir = root / "parquet-new"
            write_parquet_chunks_per_slice(old_dir, frame, chunk_size=CHUNK_SIZE)
            write_parquet_chunks(new_dir, frame, chunk_size=CHUNK_SIZE)
            same = _same_frames(new_dir, old_dir)
            _note("parquet old")
            parquet_old_s = bench_parquet(
                frame, old_dir, write_parquet_chunks_per_slice
            )
            _note("parquet new")
            parquet_new_s = bench_parquet(frame, new_dir, write_parquet_chunks)
            _note("log old")
            log_old_s = bench_log_old(root / "log-old", log_open_each_time)
            _note("log new")
            log_new_s = bench_log_new(root / "log-new")
    finally:
        sys.stdout = stdout
    if not same:
        raise SystemExit("parquet read-back differs from the per-slice oracle")
    print(f"fork_pool startup+map n={POOL_WORKERS}: {fork_s:.4f}s")
    print(f"chunk_bounds n={PARENT_ROWS}: {bounds_s * 1e6:.1f}us")
    print(
        f"pickle array {array.shape} {array.nbytes / 1e6:.1f} MB x2 tasks: "
        f"{pickle_s:.4f}s"
    )
    print(f"SharedArray create+close once: {create_s:.4f}s")
    print(
        f"SharedArray handle x2 tasks: {shared_s:.4f}s  "
        f"speedup {pickle_s / shared_s:.2f}x"
    )
    print(f"write_parquet_atomic chunks: {parquet_old_s:.4f}s")
    print(
        f"write_parquet_chunks: {parquet_new_s:.4f}s  "
        f"speedup {parquet_old_s / parquet_new_s:.2f}x  equal=True"
    )
    print(f"RunDir.log open-each-time x{LOG_LINES}: {log_old_s:.4f}s")
    print(
        f"RunDir.log held-file x{LOG_LINES}: {log_new_s:.4f}s  "
        f"speedup {log_old_s / log_new_s:.2f}x"
    )


if __name__ == "__main__":
    main()
