"""Frozen contracts with structural checks and an optional bitwise mode.

Float comparisons tolerate small platform and dependency differences unless
``QSOKIT_GOLDEN_EXACT=1``. Shapes, dtypes, NaN payloads, and container
structure stay exact. Floating-point signs are also checked in bitwise mode.
"""

from __future__ import annotations

import importlib
import json
import math
import os
import struct
from dataclasses import fields, is_dataclass, make_dataclass
from pathlib import Path

import numpy as np
import pandas as pd

_ROOT = Path(__file__).with_name("golden")
_RTOL = 1e-8
_ATOL = 1e-12


def _bitwise() -> bool:
    return os.environ.get("QSOKIT_GOLDEN_EXACT") == "1"


def _array_same(got, expected, *, rtol, atol):
    left, right = np.asarray(got), np.asarray(expected)
    assert left.dtype == right.dtype, (left.dtype, right.dtype)
    assert left.shape == right.shape, (left.shape, right.shape)
    if not np.issubdtype(left.dtype, np.inexact):
        if left.dtype.hasobject:
            for a, b in zip(left.flat, right.flat, strict=True):
                same(a, b, rtol=rtol, atol=atol)
        else:
            np.testing.assert_array_equal(left, right)
        return
    if _bitwise():
        assert left.tobytes(order="C") == right.tobytes(order="C")
        return
    left_nan = np.isnan(left)
    assert np.array_equal(left_nan, np.isnan(right))
    if left_nan.any():
        assert left[left_nan].tobytes(order="C") == right[left_nan].tobytes(order="C")
    np.testing.assert_allclose(left, right, rtol=rtol, atol=atol, equal_nan=True)


def same_frame(got, expected, *, check_dtype=True, rtol=_RTOL, atol=_ATOL):
    pd.testing.assert_frame_equal(
        got,
        expected,
        check_exact=_bitwise(),
        check_dtype=check_dtype,
        rtol=rtol,
        atol=atol,
    )
    for column in got:
        left = got[column].to_numpy()
        right = expected[column].to_numpy()
        if check_dtype or left.dtype == right.dtype:
            same(left, right, rtol=rtol, atol=atol)
        else:
            np.testing.assert_array_equal(left, right)


def same(got, expected, *, rtol=_RTOL, atol=_ATOL):
    if isinstance(got, pd.DataFrame) or isinstance(expected, pd.DataFrame):
        same_frame(got, expected, rtol=rtol, atol=atol)
    elif isinstance(got, pd.Series) or isinstance(expected, pd.Series):
        pd.testing.assert_series_equal(
            got,
            expected,
            check_exact=_bitwise(),
            check_dtype=True,
            rtol=rtol,
            atol=atol,
        )
        same(got.to_numpy(), expected.to_numpy(), rtol=rtol, atol=atol)
    elif isinstance(got, np.ndarray) or isinstance(expected, np.ndarray):
        _array_same(got, expected, rtol=rtol, atol=atol)
    elif is_dataclass(got) and is_dataclass(expected):
        assert type(got).__name__ == type(expected).__name__
        assert [f.name for f in fields(got)] == [f.name for f in fields(expected)]
        for field in fields(got):
            same(
                getattr(got, field.name),
                getattr(expected, field.name),
                rtol=rtol,
                atol=atol,
            )
    elif isinstance(got, dict) and isinstance(expected, dict):
        assert list(got) == list(expected)
        for key in got:
            same(got[key], expected[key], rtol=rtol, atol=atol)
    elif isinstance(got, (list, tuple)) and type(got) is type(expected):
        assert len(got) == len(expected)
        for a, b in zip(got, expected, strict=True):
            same(a, b, rtol=rtol, atol=atol)
    elif isinstance(got, float) and isinstance(expected, float):
        assert type(got) is type(expected)
        if _bitwise():
            assert struct.pack("!d", got) == struct.pack("!d", expected)
        elif math.isnan(got) or math.isnan(expected):
            assert math.isnan(got) and math.isnan(expected)
            assert struct.pack("!d", got) == struct.pack("!d", expected)
        elif math.isinf(got) or math.isinf(expected):
            assert got == expected
        else:
            assert math.isclose(got, expected, rel_tol=rtol, abs_tol=atol)
    elif isinstance(got, np.generic) or isinstance(expected, np.generic):
        same(np.asarray(got), np.asarray(expected), rtol=rtol, atol=atol)
    elif got is pd.NA or expected is pd.NA:
        assert got is expected
    else:
        assert type(got) is type(expected)
        assert got == expected


def _decode(value, arrays):
    if not isinstance(value, dict) or "tag" not in value:
        return value
    tag = value["tag"]
    if tag == "array":
        return arrays[value["key"]].copy()
    if tag == "object_array":
        out = np.empty(value["shape"], dtype=object)
        out.flat[:] = [_decode(v, arrays) for v in value["items"]]
        return out
    if tag == "scalar":
        return _decode(value["array"], arrays)[()]
    if tag == "float":
        return struct.unpack("!d", bytes.fromhex(value["bits"]))[0]
    if tag == "int_pairs":
        delta = _decode(value["delta"], arrays)
        return [tuple(row) for row in np.cumsum(delta, axis=0).tolist()]
    if tag == "dict":
        return {_decode(k, arrays): _decode(v, arrays) for k, v in value["items"]}
    if tag in {"list", "tuple", "set", "frozenset"}:
        cls = {"list": list, "tuple": tuple, "set": set, "frozenset": frozenset}[tag]
        return cls(_decode(v, arrays) for v in value["items"])
    if tag == "record":
        cls = make_dataclass(value["name"], [name for name, _ in value["fields"]])
        return cls(*(_decode(v, arrays) for _, v in value["fields"]))
    if tag == "frame":
        return pd.read_parquet(_ROOT / value["file"])
    if tag == "series":
        frame = pd.read_parquet(_ROOT / value["file"])
        result = frame.iloc[:, 0]
        result.name = value["name"]
        return result
    if tag == "bytes":
        return bytes.fromhex(value["hex"])
    if tag == "dtype":
        return np.dtype(value["value"])
    if tag == "type":
        return getattr(importlib.import_module(value["module"]), value["name"])
    if tag == "pandas_na":
        return pd.NA
    if tag == "path":
        return Path(value["value"])
    raise ValueError(f"unsupported frozen data tag: {tag}")


def load_golden(name):
    """Load a named case using safe JSON, numeric NPZ and parquet, never pickle."""
    if Path(name).name != name:
        raise ValueError("golden case name must not contain a path")
    manifest = json.loads((_ROOT / f"{name}.json").read_text())
    path = _ROOT / f"{name}.npz"
    if path.is_file():
        with np.load(path, allow_pickle=False) as arrays:
            return _decode(manifest, arrays)
    return _decode(manifest, {})


def assert_same(got, name):
    same(got, load_golden(name))


def call(fn, *args, **kwargs):
    try:
        return "ok", fn(*args, **kwargs)
    except Exception as exc:
        return "err", (type(exc).__name__, exc.args)


def _restore_tmp(value, root):
    if isinstance(value, str):
        return value.replace("<tmp>", str(root))
    if isinstance(value, Path):
        return Path(str(value).replace("<tmp>", str(root)))
    if isinstance(value, dict):
        return {_restore_tmp(k, root): _restore_tmp(v, root) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(_restore_tmp(v, root) for v in value)
    return value


class GoldenCase:
    """Independent call-site streams, local to one parametrized test invocation."""

    def __init__(self, name, parameter="", *, tmp_path=None):
        self._cases = load_golden(name)[parameter]
        if tmp_path is not None:
            self._cases = _restore_tmp(self._cases, tmp_path)
        self._positions = dict.fromkeys(self._cases, 0)

    def __call__(self, slot):
        position = self._positions[slot]
        self._positions[slot] += 1
        return self._cases[slot][position]

    def finish(self):
        assert self._positions == {
            key: len(value) for key, value in self._cases.items()
        }


def checked_call(fn, expected):
    """Check an operation's success or exception class without locking prose."""
    try:
        value = fn()
    except Exception as exc:
        same(("err", type(exc).__name__), expected)
        return None
    same(("ok", None), expected)
    return value
