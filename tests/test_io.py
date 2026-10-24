"""Atomic writes and chunk bounds."""

from __future__ import annotations

import json
import os
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from tests._oracle_io import write_parquet_chunks_per_slice

from goldenutil import GoldenCase, same
from qsokit.io import (
    chunk_bounds,
    write_json_atomic,
    write_parquet_atomic,
    write_parquet_chunks,
    write_text_atomic,
)


def test_contract_error_is_one_class():
    from qsokit.io import ContractError as from_io
    from qsokit.parallel import ContractError as from_parallel

    assert from_io is from_parallel
    assert from_io.__name__ == "ContractError"
    try:
        from qsokit.errors import ContractError as canonical
    except ImportError:
        return
    assert from_io is canonical


def test_chunk_bounds_empty_exact_and_remainder():
    assert chunk_bounds(0, 2000) == []
    assert chunk_bounds(1, 2000) == [(0, 1)]
    assert chunk_bounds(1999, 2000) == [(0, 1999)]
    assert chunk_bounds(2000, 2000) == [(0, 2000)]
    assert chunk_bounds(2001, 2000) == [(0, 2000), (2000, 2001)]
    assert chunk_bounds(4000, 2000) == [(0, 2000), (2000, 4000)]
    bounds = chunk_bounds(674919, 2000)
    assert len(bounds) == 338
    assert bounds[0] == (0, 2000)
    assert bounds[-1] == (674000, 674919)
    assert bounds[-1][1] - bounds[-1][0] == 919
    assert chunk_bounds(-5, 10) == []


def test_chunk_bounds_rejects_bad_size():
    with pytest.raises(Exception, match="chunk_size must be > 0") as exc:
        chunk_bounds(10, 0)
    assert type(exc.value).__name__ == "ContractError"
    with pytest.raises(Exception, match="chunk_size must be > 0"):
        chunk_bounds(10, -1)


def test_write_json_atomic_replaces_and_leaves_no_tmp(tmp_path):
    dest = tmp_path / "chunk_00000.json"
    write_json_atomic(dest, {"status": "RUNNING", "n": 1})
    write_json_atomic(dest, {"status": "COMPLETED", "n": 2})
    rec = dest.read_text()
    assert "COMPLETED" in rec
    assert '"n": 2' in rec
    leftover = list(tmp_path.glob(".chunk_00000.json.*.tmp"))
    leftover += list(tmp_path.glob("*.tmp"))
    assert leftover == []


def test_write_text_atomic_exact_bytes(tmp_path):
    dest = tmp_path / "note.txt"
    write_text_atomic(dest, "α\nβ")
    assert dest.read_text(encoding="utf-8") == "α\nβ"
    assert list(tmp_path.glob("*.tmp")) == []


def test_parquet_roundtrip_preserves_columns_and_nan(tmp_path):
    dest = tmp_path / "nested" / "rows.parquet"
    frame = pd.DataFrame({"b": [1, None], "a": ["x", "y"]})
    write_parquet_atomic(dest, frame)
    got = pd.read_parquet(dest)
    assert list(got.columns) == ["b", "a"]
    assert got["a"].tolist() == ["x", "y"]
    assert pd.isna(got["b"].iloc[1])
    assert list(dest.parent.glob("*.tmp")) == []


def _reject_replace(src, dst):
    raise RuntimeError("replace failed")


def test_text_replace_failure_leaves_no_partial(tmp_path, monkeypatch):
    dest = tmp_path / "a.txt"
    dest.write_text("old", encoding="utf-8")
    monkeypatch.setattr(os, "replace", _reject_replace)
    with pytest.raises(RuntimeError, match="replace failed"):
        write_text_atomic(dest, "new")
    assert dest.read_text(encoding="utf-8") == "old"
    assert [path for path in tmp_path.iterdir() if path != dest] == []


def test_json_fsync_failure_leaves_no_partial(tmp_path, monkeypatch):
    dest = tmp_path / "a.json"
    dest.write_text("OLD", encoding="utf-8")

    def boom(_fd):
        raise OSError("fsync failed")

    monkeypatch.setattr(os, "fsync", boom)
    with pytest.raises(OSError, match="fsync failed"):
        write_json_atomic(dest, {"a": 1})
    assert dest.read_text(encoding="utf-8") == "OLD"
    assert [path for path in tmp_path.iterdir() if path != dest] == []


def test_parquet_writer_failure_leaves_no_partial(tmp_path, monkeypatch):
    dest = tmp_path / "sub" / "x.parquet"

    def boom(self, path, index=False):
        Path(path).write_bytes(b"PARTIAL")
        raise RuntimeError("disk full")

    monkeypatch.setattr(pd.DataFrame, "to_parquet", boom)
    with pytest.raises(RuntimeError, match="disk full"):
        write_parquet_atomic(dest, pd.DataFrame({"a": [1]}))
    assert not dest.exists()
    assert list((tmp_path / "sub").iterdir()) == []


def test_reference_io_equivalence(tmp_path):
    golden = GoldenCase("io__reference_io_equivalence", "", tmp_path=tmp_path)
    samples = [0, 1, 1999, 2000, 2001, 4000, 674919, -5]
    sizes = [2000, 1, 3]
    for n in samples:
        for size in sizes:
            same(chunk_bounds(n, size), golden("line_142_44"))
    for bad in (0, -1):
        with pytest.raises(Exception) as ours:
            chunk_bounds(10, bad)
        same(type(ours.value).__name__, golden("line_148_44"))
        same(str(ours.value), golden("line_149_34"))
    rec = {"when": datetime(2020, 1, 2, 3, 4, 5, tzinfo=UTC), "n": 2, "ok": True}
    ours_json = tmp_path / "ours.json"
    write_json_atomic(ours_json, rec)
    same(ours_json.read_bytes(), golden("line_156_37"))
    assert json.loads(ours_json.read_text())["n"] == 2
    frame = pd.DataFrame(
        {"z": [1.0, float("nan")], "source_id": ["desi:2", "sdss:1-2-3"]}
    )
    ours_pq = tmp_path / "ours.parquet"
    write_parquet_atomic(ours_pq, frame)
    pd.testing.assert_frame_equal(pd.read_parquet(ours_pq), golden("line_166_60"))
    golden.finish()


def _mixed_frame() -> pd.DataFrame:
    frame = pd.DataFrame(
        {
            "z": ["p", "q", None, "s", "t"],
            "a": [1.0, np.nan, 3.0, 4.0, 5.0],
            "m": [True, False, True, False, True],
            "k": np.array([1, 2, 3, 4, 5], dtype=np.int64),
        }
    )
    frame.index = [10, 11, 12, 13, 14]
    return frame


def _assert_same_frames(left: Path, right: Path) -> None:
    got = sorted(left.glob("*.parquet"))
    exp = sorted(right.glob("*.parquet"))
    assert [path.name for path in got] == [path.name for path in exp]
    for new, old in zip(got, exp, strict=True):
        new_frame = pd.read_parquet(new)
        old_frame = pd.read_parquet(old)
        assert list(new_frame.columns) == list(old_frame.columns)
        pd.testing.assert_frame_equal(new_frame, old_frame, check_exact=True)


def test_parquet_chunks_match_per_slice_legacy(tmp_path):
    frame = _mixed_frame()
    rng = np.random.default_rng(0)
    wide = pd.DataFrame(rng.standard_normal((50, 4)), columns=["c2", "c0", "c1", "c3"])
    wide.iloc[::10, 0] = np.nan
    for label, sample, size, prefix in (
        ("mixed", frame, 2, "chunk"),
        ("wide", wide, 20, "part"),
    ):
        new = write_parquet_chunks(
            tmp_path / label / "new", sample, chunk_size=size, prefix=prefix
        )
        old = write_parquet_chunks_per_slice(
            tmp_path / label / "old", sample, chunk_size=size, prefix=prefix
        )
        assert [path.name for path in new] == [path.name for path in old]
        assert len(new) == 3
        _assert_same_frames(tmp_path / label / "new", tmp_path / label / "old")
        assert list(new[0].parent.glob("*.tmp")) == []


def test_parquet_chunks_empty_frame_writes_nothing(tmp_path):
    frame = _mixed_frame().iloc[:0]
    dest = tmp_path / "nested" / "empty"
    assert write_parquet_chunks(dest, frame, chunk_size=2) == []
    assert dest.is_dir()
    assert list(dest.iterdir()) == []


def test_parquet_chunks_rejects_bad_size(tmp_path):
    frame = _mixed_frame()
    with pytest.raises(Exception, match="chunk_size must be > 0") as exc:
        write_parquet_chunks(tmp_path, frame, chunk_size=0)
    assert type(exc.value).__name__ == "ContractError"


def test_parquet_chunks_mid_failure_leaves_no_partial(tmp_path, monkeypatch):
    import pyarrow.parquet as pq

    frame = _mixed_frame()
    dest = tmp_path / "chunks"
    calls = {"n": 0}
    real = pq.write_table

    def flaky(table, where, *args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 2:
            Path(where).write_bytes(b"PARTIAL")
            raise RuntimeError("disk full")
        return real(table, where, *args, **kwargs)

    monkeypatch.setattr(pq, "write_table", flaky)
    with pytest.raises(RuntimeError, match="disk full"):
        write_parquet_chunks(dest, frame, chunk_size=2)
    assert [path.name for path in dest.iterdir()] == ["chunk_00000.parquet"]
    oracle = write_parquet_chunks_per_slice(
        tmp_path / "oracle", frame.iloc[:2], chunk_size=2
    )
    pd.testing.assert_frame_equal(
        pd.read_parquet(dest / "chunk_00000.parquet"),
        pd.read_parquet(oracle[0]),
        check_exact=True,
    )
