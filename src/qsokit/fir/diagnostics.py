"""Quantitative checks of centring and width in saved infrared stacks."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from qsokit.fir.stacking import BAND_INFO

DIAGNOSTIC_FIELDS = (
    "bin",
    "band",
    "success",
    "shape_usable",
    "centroid_dx_arcsec",
    "centroid_dy_arcsec",
    "centroid_offset_arcsec",
    "centroid_offset_fwhm",
    "fwhm_fit_arcsec",
    "fwhm_nominal_arcsec",
    "fwhm_ratio",
    "peak_snr",
    "fit_rms_over_bg_rms",
    "edge_bias_over_bg_rms",
    "finite_fraction",
    "zero_fraction",
)


def _robust_rms(values: np.ndarray) -> float:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return np.nan
    med = np.median(values)
    rms = 1.4826 * np.median(np.abs(values - med))
    if not np.isfinite(rms) or rms <= 0:
        rms = np.std(values)
    return float(rms)


def diagnose_stack(stacked: np.ndarray, band: str) -> dict[str, float | bool]:
    """Fit a free-centroid circular Gaussian to one saved stacked image.

    The fit is a diagnostic rather than the flux estimator.  It measures a
    positional offset and a circularised width relative to the nominal beam.
    A border-median contrast, expressed in background RMS units, flags obvious
    edge structure without assigning it formal statistical significance.
    """
    image = np.asarray(stacked, dtype=float)
    if image.ndim != 2 or min(image.shape) < 7:
        return {"success": False}
    if band not in BAND_INFO:
        raise ValueError(f"unknown FIR band: {band}")

    pixscale = float(BAND_INFO[band]["pixscale"])
    fwhm_nominal = float(BAND_INFO[band]["fwhm"])
    sigma_nominal_pix = fwhm_nominal / (2.354820045 * pixscale)
    ny, nx = image.shape
    cy, cx = (np.asarray(image.shape, dtype=float) - 1.0) / 2.0
    yy, xx = np.mgrid[:ny, :nx]
    rr_arcsec = np.hypot(xx - cx, yy - cy) * pixscale
    finite = np.isfinite(image)

    outer = finite & (rr_arcsec >= 2.5 * fwhm_nominal)
    if outer.sum() < 20:
        outer = finite & (rr_arcsec >= 2.0 * fwhm_nominal)
    bg = float(np.nanmedian(image[outer])) if outer.any() else 0.0
    bg_rms = _robust_rms(image[outer])
    if not np.isfinite(bg_rms) or bg_rms <= 0:
        bg_rms = _robust_rms(image[finite] - bg)
    if not np.isfinite(bg_rms) or bg_rms <= 0:
        return {"success": False}

    fit_mask = finite & (rr_arcsec <= 2.0 * fwhm_nominal)
    if fit_mask.sum() < 12:
        return {"success": False}
    xv = xx[fit_mask].astype(float)
    yv = yy[fit_mask].astype(float)
    data = image[fit_mask]
    central = finite & (rr_arcsec <= fwhm_nominal)
    amp0 = float(np.nanmax(image[central]) - bg)
    if not np.isfinite(amp0) or amp0 <= 0:
        return {"success": False}

    def residuals(params):
        amp, x0, y0, sigma, level = params
        model = level + amp * np.exp(
            -((xv - x0) ** 2 + (yv - y0) ** 2) / (2.0 * sigma**2)
        )
        return (model - data) / bg_rms

    fwhm_pix = fwhm_nominal / pixscale
    lower = [0.0, cx - fwhm_pix, cy - fwhm_pix, 0.35 * sigma_nominal_pix, -np.inf]
    upper = [np.inf, cx + fwhm_pix, cy + fwhm_pix, 3.0 * sigma_nominal_pix, np.inf]
    fit = least_squares(
        residuals,
        x0=[amp0, cx, cy, sigma_nominal_pix, bg],
        bounds=(lower, upper),
        loss="soft_l1",
        max_nfev=20_000,
    )
    if not fit.success or not np.all(np.isfinite(fit.x)):
        return {"success": False}

    amp, x0, y0, sigma_pix, _level = fit.x
    dx_arcsec = float((x0 - cx) * pixscale)
    dy_arcsec = float((y0 - cy) * pixscale)
    offset_arcsec = float(np.hypot(dx_arcsec, dy_arcsec))
    fwhm_fit = float(2.354820045 * sigma_pix * pixscale)

    border = max(1, int(round(0.05 * min(image.shape))))
    edge_medians = []
    for edge in (
        image[:border, :],
        image[-border:, :],
        image[:, :border],
        image[:, -border:],
    ):
        vals = edge[np.isfinite(edge)]
        if vals.size:
            edge_medians.append(float(np.median(vals)))
    edge_bias = (
        max(abs(value - bg) for value in edge_medians) / bg_rms
        if edge_medians
        else np.nan
    )
    fit_rms = _robust_rms(residuals(fit.x))
    peak_snr = float(amp / bg_rms)
    return {
        "success": True,
        "shape_usable": peak_snr >= 5.0,
        "centroid_dx_arcsec": dx_arcsec,
        "centroid_dy_arcsec": dy_arcsec,
        "centroid_offset_arcsec": offset_arcsec,
        "centroid_offset_fwhm": offset_arcsec / fwhm_nominal,
        "fwhm_fit_arcsec": fwhm_fit,
        "fwhm_nominal_arcsec": fwhm_nominal,
        "fwhm_ratio": fwhm_fit / fwhm_nominal,
        "peak_snr": peak_snr,
        "fit_rms_over_bg_rms": fit_rms,
        "edge_bias_over_bg_rms": float(edge_bias),
        "finite_fraction": float(finite.mean()),
        "zero_fraction": float(np.mean(image[finite] == 0.0)),
    }


def diagnose_campaign(stamp_root: Path, output_csv: Path) -> list[dict]:
    """Diagnose every ``bin*/<band>.npy`` stack and write a tidy CSV."""
    stamp_root = Path(stamp_root)
    if not stamp_root.is_dir():
        raise FileNotFoundError(stamp_root)
    rows = []
    bin_dirs = sorted(stamp_root.glob("bin*"), key=lambda p: int(p.name[3:]))
    for bin_dir in bin_dirs:
        bin_id = int(bin_dir.name[3:])
        for band in BAND_INFO:
            path = bin_dir / f"{band}.npy"
            if not path.is_file():
                continue
            row = {"bin": bin_id, "band": band}
            row.update(diagnose_stack(np.load(path), band))
            rows.append(row)

    output_csv = Path(output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=DIAGNOSTIC_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, np.nan) for key in DIAGNOSTIC_FIELDS})
    return rows
