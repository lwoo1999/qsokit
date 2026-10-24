"""Gaussian line utilities used by the [O II]/[Ne V] model."""

from __future__ import annotations

import numpy as np

C_KMS = 299792.0


def multi_gauss(x, *params):
    x = np.asarray(x, dtype=float)
    res = np.zeros_like(x, dtype=float)
    vals = list(params)
    while vals:
        amp, mu, sigma = vals.pop(0), vals.pop(0), vals.pop(0)
        res += amp * np.exp(-((x - mu) ** 2) / 2.0 / sigma**2)
    return res


def v2l(l0, v):
    return l0 * np.sqrt((C_KMS + v) / (C_KMS - v))


def l2v(l0, lam):
    return C_KMS * (lam**2 - l0**2) / (lam**2 + l0**2)
