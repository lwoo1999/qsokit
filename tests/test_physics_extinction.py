"""Frozen numerical contracts for physics_extinction."""

from __future__ import annotations

import numpy as np

from goldenutil import GoldenCase, same
from qsokit.physics.extinction import av_eff, interp_linear_ends


def test_golden_extinction():
    golden = GoldenCase("physics_extinction__extinction", "")
    fir = np.array([1.0, 2.0, np.nan, 4.0])
    oii = np.array([0.5, 1.0, 1.0, 0.0])
    same(av_eff(fir, oii), golden("line_26_28"))
    same(av_eff(fir, oii, aoii_to_av=0.4), golden("line_27_44"))
    x_new = np.array([-1.0, 0.0, 0.5, 3.0, 5.0])
    grid = np.array([0.0, 1.0, 3.0])
    values = np.array([0.2, 1.0, 0.4])
    same(interp_linear_ends(x_new, grid, values), golden("line_33_8"))
    golden.finish()
