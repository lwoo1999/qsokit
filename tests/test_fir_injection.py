"""Frozen numerical contracts for fir_injection."""

from __future__ import annotations

import numpy as np

from goldenutil import GoldenCase, same
from qsokit.fir.injection import (
    aperture_flux,
    injection_bias_report,
    measure_estimators,
    simulate_stamps,
)


def test_golden_injection():
    golden = GoldenCase("fir_injection__injection", "")
    fluxes = np.array([1.0, 2.0, 4.0, 8.0])
    stamps, psf = simulate_stamps(fluxes, noise=0.1, seed=3, stamp_pix=21)
    same(stamps, golden("line_43_18"))
    same(psf, golden("line_44_15"))
    same(aperture_flux(stamps[0], psf, 6.0), golden("line_47_8"))
    w_bol = np.array([1.0, 1.5, 0.5, 2.0])
    same(measure_estimators(stamps, w_bol, psf, 6.0), golden("line_52_8"))
    same(
        injection_bias_report(n_members=12, noise_levels=(0.0, 0.2), n_real=3, seed=5),
        golden("line_56_8"),
    )
    golden.finish()
