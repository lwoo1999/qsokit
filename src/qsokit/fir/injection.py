"""Injection validation for the mean / A (median) / B stack estimators.

Simulates Gaussian-PSF point-source stamps with controlled noise and a
skewed (lognormal) true-flux distribution, stacks them with each estimator,
and compares the measured aperture flux against the known mean/median of the
true fluxes. Exists to QUANTIFY the known median-image vs mean-flux skew
bias (Schreiber+2015 appendix), not to replace it: a validation utility.
"""

from __future__ import annotations

import numpy as np

from qsokit.fir.estimators import stack_image
from qsokit.fir.stacking import combine_stamps


def simulate_stamps(
    fluxes,
    *,
    stamp_pix: int = 25,
    psf_sigma_pix: float = 2.0,
    noise: float = 0.0,
    seed: int = 0,
):
    """Centered Gaussian-PSF stamps (peak = flux) plus Gaussian noise.

    Returns (stamps [n, pix, pix], psf [pix, pix] peak-normalized).
    """
    fluxes = np.asarray(fluxes, dtype=float)
    rng = np.random.default_rng(int(seed))
    yy, xx = np.mgrid[0:stamp_pix, 0:stamp_pix]
    c = (stamp_pix - 1) / 2.0
    r2 = (yy - c) ** 2 + (xx - c) ** 2
    psf = np.exp(-r2 / (2.0 * psf_sigma_pix**2))
    stamps = fluxes[:, None, None] * psf[None, :, :]
    if noise > 0:
        stamps = stamps + rng.normal(0.0, float(noise), stamps.shape)
    return stamps, psf


def aperture_flux(stacked, psf, r_ap: float) -> float:
    """Background-corrected circular-aperture flux with PSF-derived EEF."""
    stacked = np.asarray(stacked, dtype=float)
    ny, nx = stacked.shape
    yy, xx = np.mgrid[0:ny, 0:nx]
    c = (ny - 1) / 2.0
    r = np.hypot(yy - c, xx - c)
    in_ap = (r <= r_ap) & np.isfinite(stacked)
    in_bg = (r >= 2.0 * r_ap) & (r <= 3.0 * r_ap) & np.isfinite(stacked)
    bg = float(np.nanmedian(stacked[in_bg])) if in_bg.any() else 0.0
    eef = float(np.sum(np.asarray(psf, dtype=float)[r <= r_ap]))
    if eef <= 0:
        return np.nan
    return float(np.nansum(stacked[in_ap] - bg)) / eef


def measure_estimators(stamps, w_bol, psf, r_ap: float) -> dict:
    """Aperture flux of the mean, A (median), and B stacks of ``stamps``."""
    stamps = np.asarray(stamps, dtype=float)
    return {
        "mean": aperture_flux(combine_stamps(stamps), psf, r_ap),
        "A": aperture_flux(stack_image(stamps, "A"), psf, r_ap),
        "B": aperture_flux(stack_image(stamps, "B", w_bol=w_bol), psf, r_ap),
    }


def injection_bias_report(
    *,
    n_members: int = 60,
    noise_levels=(0.0, 0.1, 0.3),
    sigma_lognormal: float = 0.6,
    n_real: int = 20,
    stamp_pix: int = 25,
    psf_sigma_pix: float = 2.0,
    r_ap: float = 6.0,
    seed: int = 11,
) -> list[dict]:
    """Relative bias of each estimator vs noise level for a lognormal sample.

    True fluxes are lognormal (median 1 mJy, sigma = sigma_lognormal);
    bolometric weights w_bol are an independent lognormal. Per noise level the
    report averages over ``n_real`` realizations and gives, for each
    estimator, the bias against the statistic it targets on the noiseless
    fluxes -- the quantity the forward model predicts: mean vs mean(f), A vs
    median(f), B vs median(f/w)*median(w) -- and against the true mean (the
    skew bias).
    """
    rng = np.random.default_rng(int(seed))
    rows = []
    for noise in noise_levels:
        acc = {"mean": [], "A": [], "B": []}
        true_mean = []
        true_median = []
        true_b = []
        for real in range(int(n_real)):
            fluxes = rng.lognormal(0.0, float(sigma_lognormal), int(n_members))
            w_bol = rng.lognormal(0.0, 0.5, int(n_members))
            stamps, psf = simulate_stamps(
                fluxes,
                stamp_pix=int(stamp_pix),
                psf_sigma_pix=float(psf_sigma_pix),
                noise=float(noise),
                seed=int(seed) + 1000 * real,
            )
            meas = measure_estimators(stamps, w_bol, psf, float(r_ap))
            for key, val in meas.items():
                acc[key].append(val)
            true_mean.append(float(np.mean(fluxes)))
            true_median.append(float(np.median(fluxes)))
            true_b.append(float(np.median(fluxes / w_bol) * np.median(w_bol)))
        tm = float(np.mean(true_mean))
        tmed = float(np.mean(true_median))
        targets = {"mean": tm, "A": tmed, "B": float(np.mean(true_b))}
        row = {
            "noise": float(noise),
            "sigma_lognormal": float(sigma_lognormal),
            "true_mean": tm,
            "true_median": tmed,
        }
        for key in ("mean", "A", "B"):
            est = float(np.mean(acc[key]))
            target = targets[key]
            row[f"{key}_rel_bias_vs_target"] = est / target - 1.0
            row[f"{key}_rel_bias_vs_mean"] = est / tm - 1.0
            row[f"{key}_rel_scatter"] = float(np.std(acc[key]) / target)
        rows.append(row)
    return rows
