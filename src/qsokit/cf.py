"""Hot-dust covering factor and residual CF_k. CF here is dust-only."""

from __future__ import annotations

import numpy as np
from scipy.optimize import lsq_linear

from qsokit.errors import ContractError


def log_cf(l_dust_1to3, log_l5100) -> np.ndarray:
    ld = np.asarray(l_dust_1to3, dtype=float)
    logl = np.asarray(log_l5100, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(np.isfinite(ld) & (ld > 0), np.log10(ld) - logl, np.nan)


def cf_k_coefficients(logcf, log_l5100, z, log_mbh):
    """Return ``(k1, k2, k3, b)``. ``k2`` multiplies ``log10(1+z)``."""
    logcf = np.asarray(logcf, dtype=float)
    log_l5100 = np.asarray(log_l5100, dtype=float)
    z = np.asarray(z, dtype=float)
    log_mbh = np.asarray(log_mbh, dtype=float)
    ok = (
        np.isfinite(logcf)
        & np.isfinite(log_l5100)
        & np.isfinite(z)
        & np.isfinite(log_mbh)
    )
    if ok.sum() < 4:
        raise ContractError("need ≥4 finite rows to fit CF_k")
    xss = np.vstack([log_l5100[ok], np.log10(1.0 + z[ok]), log_mbh[ok]])
    a = np.ones((ok.sum(), 4))
    a[:, :-1] = xss.T
    return lsq_linear(a, logcf[ok]).x


def apply_cf_k(logcf, log_l5100, z, log_mbh, coef):
    """Apply existing CF_k coefficients. Output is aligned to the input arrays."""
    logcf = np.asarray(logcf, dtype=float)
    log_l5100 = np.asarray(log_l5100, dtype=float)
    z = np.asarray(z, dtype=float)
    log_mbh = np.asarray(log_mbh, dtype=float)
    coef = np.asarray(coef, dtype=float)
    if coef.shape != (4,):
        raise ContractError(
            f"CF_k coefficients must be (k1, k2, k3, b), got shape {coef.shape}"
        )
    k1, k2, k3, b = coef
    pred = k1 * log_l5100 + k2 * np.log10(1.0 + z) + k3 * log_mbh + b
    return logcf - pred


def residual_cf_k(logcf, log_l5100, z, log_mbh):
    """Regress log CF on log L5100, log(1+z), log MBH. Returns (logcf_k, coeffs).

    ``coeffs`` is (k1, k2, k3, b). Fit only on finite rows; output aligned to input.
    """
    coef = cf_k_coefficients(logcf, log_l5100, z, log_mbh)
    return apply_cf_k(logcf, log_l5100, z, log_mbh, coef), coef
