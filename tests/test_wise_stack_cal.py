"""Frozen numerical contracts for wise_stack_cal."""

from __future__ import annotations

import numpy as np
import pytest

from goldenutil import GoldenCase, same
from qsokit.wise.stack_cal import (
    factor_on_stack_csv,
    fit_c_ap,
    load_band_cal,
    net_to_jy,
    operator_fingerprint,
)


def test_stamp_size_is_required():
    with pytest.raises(TypeError):
        operator_fingerprint()
    with pytest.raises(TypeError):
        load_band_cal(".", "w4")


def test_golden_stack_cal():
    golden = GoldenCase("wise_stack_cal__stack_cal", "")
    net = np.array([1000000.0, 2000000.0, np.nan])
    got = net_to_jy(net, "w4")
    same(got.dtype, golden("line_32_24"))
    same(got, golden("line_33_31"))
    same(factor_on_stack_csv(1.2, "w3"), golden("line_34_45"))
    aw = np.tile(np.array([1.0, 1.2, 0.8, 1.1, 0.9, 1.05]), 4)
    refs = np.full(aw.size, 100000000.0)
    same(fit_c_ap(aw, refs, "w4", n_boot=20, seed=1), golden("line_37_58"))
    same(operator_fingerprint(stamp_px=60), golden("line_40_48"))
    golden.finish()
