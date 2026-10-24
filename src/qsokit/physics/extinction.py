"""Effective A_V from the FIR vs [O II] SFR ratio."""

from __future__ import annotations

import numpy as np

from qsokit.constants import AOII_TO_AV


def av_eff(sfr_fir, sfr_oii, *, aoii_to_av: float = AOII_TO_AV) -> np.ndarray:
    fir = np.asarray(sfr_fir, dtype=float)
    oii = np.asarray(sfr_oii, dtype=float)
    return 2.5 * np.log10(fir / oii) * aoii_to_av


def interp_linear_ends(x_new, x_grid, values):
    """np.interp plus linear extrapolation at both ends (Fig. 3)."""
    x_new = np.asarray(x_new, dtype=float)
    x_grid = np.asarray(x_grid, dtype=float)
    values = np.asarray(values, dtype=float)
    res = np.interp(x_new, x_grid, values)
    left = x_new < x_grid[0]
    right = x_new > x_grid[-1]
    ls = (values[1] - values[0]) / (x_grid[1] - x_grid[0])
    rs = (values[-1] - values[-2]) / (x_grid[-1] - x_grid[-2])
    res[left] = values[0] + ls * (x_new[left] - x_grid[0])
    res[right] = values[-1] + rs * (x_new[right] - x_grid[-1])
    return res
