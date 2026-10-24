"""Mean and median composites from a specm cube. Axis 0 is SourceId order."""

from __future__ import annotations

import numpy as np

from qsokit.errors import ContractError

WW = np.linspace(0.222, 0.383, 5000)
WW_A = WW * 1e4
SPECM_NWAVE = 5000
SPECM_MIN_VALID = 100
SPECM_ERR_CLIP = 100.0
SPECM_NORM_LO_A = 3000.0 - 10.0
SPECM_NORM_HI_A = 3000.0 + 10.0
SPECM_NORM_MIN_FRAC = 0.2
SPECM_NORM_MASK = (WW_A >= SPECM_NORM_LO_A) & (WW_A <= SPECM_NORM_HI_A)

MAD_TO_SIGMA = 1.4826
SIGMA_PIX_FLOOR_FRAC = 0.05


def composite_from_indices(data, idx) -> tuple[np.ndarray, np.ndarray]:
    """Inverse-variance-like mean used by the MCMC worker.

    ``data`` is ``(n, 2, nwave)``: flux, err. ``idx`` are rows in that cube.
    """
    data = np.asarray(data)
    idx = np.asarray(idx, dtype=int)
    if idx.size < 2:
        raise ContractError("composite needs ≥2 spectra")
    flux = np.mean(data[idx, 0], axis=0)
    err = np.sqrt(np.mean(data[idx, 1] ** 2, axis=0) / idx.size)
    return flux, err


def median_composite_from_indices(data, idx) -> np.ndarray:
    """Per-pixel NaN-median flux composite over rows ``idx`` of a specm cube.

    ``data`` is ``(n, 2, nwave)``: flux, err. All-NaN pixels stay NaN; the
    caller treats any NaN/inf pixel as an invalid composite.
    """
    data = np.asarray(data)
    idx = np.asarray(idx, dtype=int)
    if idx.size < 2:
        raise ContractError("composite needs ≥2 spectra")
    return np.nanmedian(data[idx, 0], axis=0)


def sigma_pix_from_bootstraps(
    composites, *, floor_frac: float = SIGMA_PIX_FLOOR_FRAC
) -> tuple[np.ndarray, np.ndarray, float, int]:
    """Per-pixel bootstrap dispersion of the median-composite statistic.

    ``composites`` is ``(n_boot, nwave)``. Rows with any NaN/inf are invalid
    and excluded. σ_pix = 1.4826 × per-pixel MAD across valid rows, floored at
    ``floor_frac`` × median(σ_pix) over positive pixels. If no pixel has a
    positive dispersion the function refuses (ContractError) rather than
    returning a zero sigma that would divide the likelihood by zero.
    Returns ``(sigma, valid_mask, floor, n_floored)``; floored pixels include
    any zero-dispersion pixels.
    """
    composites = np.asarray(composites, dtype=float)
    if composites.ndim != 2:
        raise ContractError("bootstrap composites must be (n_boot, nwave)")
    valid = np.isfinite(composites).all(axis=1)
    rows = composites[valid]
    if rows.shape[0] < 2:
        raise ContractError("need ≥2 valid bootstrap composites for σ_pix")
    med = np.median(rows, axis=0)
    mad = np.median(np.abs(rows - med), axis=0)
    sigma = MAD_TO_SIGMA * mad
    pos = sigma[np.isfinite(sigma) & (sigma > 0)]
    if pos.size == 0:
        raise ContractError(
            "σ_pix has no valid positive scale (all bootstrap MADs zero); "
            "refusing to hand a zero sigma to the likelihood"
        )
    # Floor from the positive pixels only: if >50% of pixels have MAD=0 the
    # full-array median is 0 and a naive 5% floor would stay 0.
    floor = float(floor_frac * np.median(pos))
    n_floored = int((sigma < floor).sum())
    sigma = np.maximum(sigma, floor)
    return sigma, valid, floor, n_floored


def composites_for_bins(
    data, bin_id, *, n_bins: int
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Per-bin (wavelength, flux, err). Empty bins are omitted from the list."""
    bin_id = np.asarray(bin_id)
    out = []
    for b in range(n_bins):
        idx = np.flatnonzero(bin_id == b)
        if idx.size < 2:
            continue
        flux, err = composite_from_indices(data, idx)
        out.append((WW.copy(), flux, err))
    return out
