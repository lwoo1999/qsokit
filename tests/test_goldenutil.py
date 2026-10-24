"""The fixture comparator locks structure and offers an opt-in bitwise mode."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
import pytest

from goldenutil import same


@pytest.mark.parametrize(
    "left,right",
    [
        (np.array([1.0]), np.array([np.nextafter(1.0, 2.0)])),
        (np.array([-0.0]), np.array([0.0])),
        (np.array([1], dtype=np.int32), np.array([1], dtype=np.int64)),
        (np.ones((1, 2)), np.ones(2)),
        (1.0, np.nextafter(1.0, 2.0).item()),
        (-0.0, 0.0),
        ([1, 2], (1, 2)),
        ({"a": 1, "b": 2}, {"b": 2, "a": 1}),
        (pd.DataFrame({"x": [-0.0]}), pd.DataFrame({"x": [0.0]})),
    ],
)
def test_consumer_visible_bits_types_shapes_and_order_cannot_drift(
    left, right, monkeypatch
):
    monkeypatch.setenv("QSOKIT_GOLDEN_EXACT", "1")
    with pytest.raises(AssertionError):
        same(left, right)


def test_small_platform_rounding_is_tolerated_but_regressions_are_not(monkeypatch):
    monkeypatch.delenv("QSOKIT_GOLDEN_EXACT", raising=False)
    same(np.array([1.0]), np.array([np.nextafter(1.0, 2.0)]))
    same(1.0, np.nextafter(1.0, 2.0).item())
    with pytest.raises(AssertionError):
        same(1.0, 1.0 + 1e-6)


def test_nan_payloads_and_numpy_scalar_types_are_exact():
    nan_a = np.array([0x7FF8000000000001], dtype=np.uint64).view(np.float64)
    nan_b = np.array([0x7FF8000000000002], dtype=np.uint64).view(np.float64)
    same(nan_a, nan_a.copy())
    with pytest.raises(AssertionError):
        same(nan_a, nan_b)
    same(np.int32(7), np.int32(7))
    with pytest.raises(AssertionError):
        same(np.int32(7), np.int64(7))


def test_nested_records_preserve_field_values_and_missing_values(monkeypatch):
    monkeypatch.setenv("QSOKIT_GOLDEN_EXACT", "1")

    @dataclass
    class Measurement:
        flux: np.ndarray
        flags: tuple

    value = Measurement(np.array([1.0, -0.0]), (None, pd.NA, "clean"))
    same(value, Measurement(value.flux.copy(), value.flags))
    with pytest.raises(AssertionError):
        same(value, Measurement(np.array([1.0, 0.0]), value.flags))
