"""Frozen numerical contracts for fir_diagnostics."""

from __future__ import annotations

import numpy as np

from goldenutil import GoldenCase, same
from qsokit.fir.diagnostics import diagnose_campaign, diagnose_stack
from qsokit.fir.stacking import BAND_INFO


def _image(band: str, seed: int) -> np.ndarray:
    pixscale = BAND_INFO[band]["pixscale"]
    nominal = BAND_INFO[band]["fwhm"]
    n = 41
    yy, xx = np.mgrid[:n, :n]
    center = (n - 1) / 2
    sigma_pix = nominal / (2.354820045 * pixscale)
    image = np.exp(-((xx - center) ** 2 + (yy - center) ** 2) / (2 * sigma_pix**2))
    image += np.random.default_rng(seed).normal(0.0, 0.002, image.shape)
    return image


def test_golden_diagnostics(tmp_path):
    golden = GoldenCase("fir_diagnostics__diagnostics", "", tmp_path=tmp_path)
    image = _image("250um", 7)
    same(diagnose_stack(image, "250um"), golden("line_52_42"))
    root = tmp_path / "stamps" / "bin0"
    root.mkdir(parents=True)
    saved = _image("100um", 2)
    np.save(root / "100um.npy", saved)
    rows = diagnose_campaign(root.parent, tmp_path / "a.csv")
    same(rows, golden("line_59_16"))
    golden.finish()
