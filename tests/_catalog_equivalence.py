"""Exact comparisons shared by catalog reader scenarios."""

from dataclasses import fields, is_dataclass

import numpy as np
import pandas as pd


def same(got, expect):
    if is_dataclass(got):
        assert [f.name for f in fields(got)] == [f.name for f in fields(expect)]
        for field in fields(got):
            same(getattr(got, field.name), getattr(expect, field.name))
    elif isinstance(got, dict):
        assert got.keys() == expect.keys()
        for key in got:
            same(got[key], expect[key])
    elif isinstance(got, pd.DataFrame):
        pd.testing.assert_frame_equal(got, expect, check_exact=True)
        for name in got:
            same(got[name].to_numpy(), expect[name].to_numpy())
    else:
        a, b = np.asarray(got), np.asarray(expect)
        assert a.dtype == b.dtype
        assert a.shape == b.shape
        if a.dtype.kind == "f":
            assert np.array_equal(np.isnan(a), np.isnan(b))
            assert np.array_equal(a, b, equal_nan=True)
        else:
            assert np.array_equal(a, b)


def outcome(fn, *args, **kwargs):
    try:
        return fn(*args, **kwargs)
    except Exception as exc:
        return type(exc).__name__, exc.args
