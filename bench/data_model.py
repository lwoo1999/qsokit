"""Production-scale timings for the data-model hot paths.

Run from the worktree:

    ./.venv/bin/python bench/data_model.py

No extra dependencies. Prints one JSON object per finished probe and writes
bench/results_data_model.json when the run finishes. Repeat count is 5;
the reported figure is the median.
"""

from __future__ import annotations

import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd

from qsokit.binning import bin_equal_n
from qsokit.catalogs.match import match_source_ids
from qsokit.hashing import file_sha256
from qsokit.ids import SourceId, as_source_id
from qsokit.table import FitTable, SourceTable, assert_aligned, scatter_fit_columns

N_PARENT = 2_100_000
N_FIT = 83_000
N_MATCH_SRC = 100_000
N_MATCH_CAT = 1_000_000
N_PARENT_COLS = 16
HASH_BYTES = 256 * 1024 * 1024
REPEATS = 5
PAIRS = (("sdss", "sdss_oii_nb2m"), ("desi", "desi_oii_nb2m"))
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "bench" / "results_data_model.json"


def median(samples: list[float]) -> float:
    ordered = sorted(samples)
    return ordered[len(ordered) // 2]


def time_call(fn, repeats: int = REPEATS) -> dict:
    samples = []
    for _ in range(repeats):
        started = time.perf_counter()
        fn()
        samples.append(time.perf_counter() - started)
    return {
        "median_s": median(samples),
        "min_s": min(samples),
        "max_s": max(samples),
        "samples_s": samples,
    }


def emit(name: str, payload: dict) -> None:
    row = {"name": name, **payload}
    print(json.dumps(row), flush=True)
    return row


def build_parent(rng: np.random.Generator) -> pd.DataFrame:
    n_sdss = N_PARENT // 2
    n_desi = N_PARENT - n_sdss
    sdss_i = np.arange(n_sdss, dtype=np.int64)
    desi_i = np.arange(n_desi, dtype=np.int64)
    sdss = pd.Series(sdss_i, dtype="int64")
    desi = pd.Series(desi_i, dtype="int64")
    sdss_id = (
        "sdss:"
        + (1000 + sdss // 1000).astype(str)
        + "-"
        + (55000 + sdss % 8000).astype(str)
        + "-"
        + ((sdss % 500) + 1).astype(str)
    )
    desi_id = "desi:" + (desi + 1).astype(str)
    ids = pd.concat([sdss_id, desi_id], ignore_index=True)
    survey = pd.concat(
        [
            pd.Series(["sdss"] * n_sdss),
            pd.Series(["desi"] * n_desi),
        ],
        ignore_index=True,
    )
    order = rng.permutation(N_PARENT)
    frame = pd.DataFrame(
        {
            "source_id": ids.to_numpy()[order],
            "survey": survey.to_numpy()[order],
            "z": rng.uniform(0.3, 2.0, N_PARENT),
            "log_mbh": rng.normal(8.5, 0.4, N_PARENT),
            "ra": rng.uniform(0.0, 360.0, N_PARENT),
            "dec": rng.uniform(-10.0, 70.0, N_PARENT),
        }
    )
    for i in range(N_PARENT_COLS - frame.shape[1]):
        frame[f"c{i}"] = rng.normal(size=N_PARENT)
    return frame


def build_fits(parent: SourceTable, rng: np.random.Generator) -> FitTable:
    picked = rng.choice(N_PARENT, size=N_FIT, replace=False)
    sub = parent.frame.iloc[picked]
    return FitTable(
        pd.DataFrame(
            {
                "source_id": sub["source_id"].to_numpy(),
                "fit_id": np.where(
                    sub["survey"].to_numpy() == "sdss",
                    "sdss_oii_nb2m",
                    "desi_oii_nb2m",
                ),
                "chi2": rng.uniform(0.5, 20.0, N_FIT),
                "nband": np.int32(7),
                "log_cf": rng.normal(0.2, 0.3, N_FIT),
                "log_l5100_fit": rng.normal(44.5, 0.4, N_FIT),
                "success": True,
            }
        )
    )


def breakdown_init(frame: pd.DataFrame) -> dict:
    """Time copy, ``SourceId.parse``, and the duplicate check separately.

    ``SourceTable`` skips ``SourceId.parse`` when ``source_id`` is already
    canonical. ``source_table_init`` is the end-to-end number.
    """
    samples = {"copy": [], "parse": [], "finish": []}
    for _ in range(REPEATS):
        started = time.perf_counter()
        df = frame.copy()
        samples["copy"].append(time.perf_counter() - started)
        started = time.perf_counter()
        parsed = [str(SourceId.parse(s)) for s in df["source_id"]]
        samples["parse"].append(time.perf_counter() - started)
        started = time.perf_counter()
        df["source_id"] = parsed
        df["source_id"].duplicated().any()
        df.reset_index(drop=True)
        samples["finish"].append(time.perf_counter() - started)
    return {key: median(value) for key, value in samples.items()}


def hash_with_chunk(path: Path, chunk: int) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    rng = np.random.default_rng(20261022)
    started = time.perf_counter()
    frame = build_parent(rng)
    print(
        json.dumps(
            {
                "name": "setup_parent",
                "rows": N_PARENT,
                "cols": int(frame.shape[1]),
                "seconds": time.perf_counter() - started,
            }
        ),
        flush=True,
    )
    rows = []
    rows.append(emit("source_table_init", time_call(lambda: SourceTable(frame))))
    parent = SourceTable(frame)
    rows.append(emit("source_table_init_breakdown_median", breakdown_init(frame)))
    rows.append(emit("source_table_ids", time_call(lambda: parent.ids())))
    rows.append(emit("source_table_id_strings", time_call(lambda: parent.id_strings())))
    texts = parent.id_strings()
    rows.append(
        emit(
            "as_source_id_loop",
            time_call(lambda: [as_source_id(s) for s in texts]),
        )
    )
    column = np.arange(N_PARENT, dtype=np.float64)
    rows.append(
        emit("source_table_assign", time_call(lambda: parent.assign(extra=column)))
    )
    started = time.perf_counter()
    fits = build_fits(parent, rng)
    print(
        json.dumps(
            {
                "name": "setup_fits",
                "rows": N_FIT,
                "seconds": time.perf_counter() - started,
            }
        ),
        flush=True,
    )
    mask = rng.random(N_PARENT) < 0.7
    rows.append(
        emit(
            "scatter_fit_columns",
            time_call(
                lambda: scatter_fit_columns(
                    parent,
                    fits,
                    PAIRS,
                    ("log_cf", "log_l5100_fit", "chi2"),
                    mask=mask,
                )
            ),
        )
    )
    rows.append(
        emit(
            "join_onto_sdss",
            time_call(lambda: fits.join_onto(parent, fit_id="sdss_oii_nb2m")),
        )
    )
    rows.append(
        emit(
            "bin_equal_n",
            time_call(lambda: bin_equal_n(parent, mask=mask, key="z", n_bins=10)),
        )
    )
    copied = texts.copy()
    rows.append(
        emit(
            "assert_aligned",
            time_call(lambda: assert_aligned(texts, copied)),
        )
    )
    blob = ROOT / "bench" / "_hash_blob.bin"
    blob.write_bytes(b"")
    with blob.open("wb") as handle:
        remaining = HASH_BYTES
        block = b"\x5a" * (8 * 1024 * 1024)
        while remaining:
            take = block if remaining >= len(block) else block[:remaining]
            handle.write(take)
            remaining -= len(take)
    rows.append(emit("file_sha256_1MiB", time_call(lambda: file_sha256(blob))))
    for chunk, label in ((4 * 1024 * 1024, "4MiB"), (16 * 1024 * 1024, "16MiB")):
        rows.append(
            emit(
                f"hash_chunk_{label}",
                time_call(lambda chunk=chunk: hash_with_chunk(blob, chunk)),
            )
        )
    digest = file_sha256(blob)
    assert hash_with_chunk(blob, 16 * 1024 * 1024) == digest
    blob.unlink()

    cat_ra = rng.uniform(0.0, 360.0, N_MATCH_CAT)
    cat_dec = rng.uniform(-60.0, 60.0, N_MATCH_CAT)
    src_ra = cat_ra[:N_MATCH_SRC] + rng.normal(0.0, 1e-6, N_MATCH_SRC)
    src_dec = cat_dec[:N_MATCH_SRC].copy()
    cat_ids = np.array([f"desi:{i + 1}" for i in range(N_MATCH_CAT)], dtype=object)
    rows.append(
        emit(
            "match_source_ids",
            time_call(
                lambda: match_source_ids(
                    src_ra,
                    src_dec,
                    cat_ra,
                    cat_dec,
                    cat_ids,
                    radius_arcsec=1.0,
                )
            ),
        )
    )
    machine = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "machine": platform.machine(),
    }
    OUT.write_text(json.dumps({"machine": machine, "rows": rows}, indent=2) + "\n")
    print(json.dumps({"name": "wrote", "path": str(OUT)}), flush=True)


if __name__ == "__main__":
    main()
