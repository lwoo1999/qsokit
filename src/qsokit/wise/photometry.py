"""WISE aperture photometry and inverse-Lbol catalog averages."""

from __future__ import annotations

import astropy.units as u
import numpy as np
from astropy.coordinates import SkyCoord
from astropy.table import Table

from qsokit.catalogs.photometry import WISE_MATCH_ARCSEC, w3_det_clean
from qsokit.constants import (
    UNWISE_PIXSCALE,
    WISE_ANNULUS_ARCSEC,
    WISE_AP_ARCSEC,
    WISE_AP_CORR_MAG,
    WISE_CATALOG_LAM_UM,
    WISE_CATALOG_ZP_FLAMBDA,
    WISE_VEGA_ZP_JY,
)
from qsokit.fir.stacking import inverse_lbol_weights


def measure_aperture(stack, band: str, *, pixscale: float = UNWISE_PIXSCALE) -> dict:
    """Standard WISE aperture (Cutri+2012 / ericofk). stack in Vega nMgy/pix."""
    stack = np.asarray(stack, dtype=float)
    ny, nx = stack.shape
    yy, xx = np.mgrid[0:ny, 0:nx]
    cx, cy = nx / 2 - 0.5, ny / 2 - 0.5
    rr = np.hypot(xx - cx, yy - cy)
    r_ap = WISE_AP_ARCSEC[band] / pixscale
    r_in, r_out = WISE_ANNULUS_ARCSEC[0] / pixscale, WISE_ANNULUS_ARCSEC[1] / pixscale
    ap = rr <= r_ap
    an = (rr >= r_in) & (rr <= r_out) & np.isfinite(stack)
    vals = stack[an]
    for _ in range(5):
        if vals.size == 0:
            break
        mu, sd = np.nanmean(vals), np.nanstd(vals)
        if not np.isfinite(sd) or sd == 0:
            break
        vals = vals[np.abs(vals - mu) <= 3.0 * sd]
    bkg = float(np.mean(vals)) if vals.size else 0.0
    net = float(np.nansum(stack[ap] - bkg))
    total = net * 10.0 ** (0.4 * WISE_AP_CORR_MAG[band])
    mag = -2.5 * (np.log10(max(total, 1e-30)) - 9)
    flux_jy = 10 ** (-0.4 * mag) * WISE_VEGA_ZP_JY[band]
    return {
        "flux_jy": flux_jy,
        "flux_mJy": flux_jy * 1e3,
        "net_nmgy": net,
        "bkg": bkg,
        "ap_corr_mag": WISE_AP_CORR_MAG[band],
    }


def vega_mag_to_mjy(mag, band_idx: int):
    """AllWISE catalog Vega mag → mJy. Band 0–3 = W1–W4."""
    mag = np.asarray(mag, dtype=float)
    zp = WISE_CATALOG_ZP_FLAMBDA[int(band_idx)]
    lam = WISE_CATALOG_LAM_UM[int(band_idx)]
    f_lambda = np.power(10.0, -mag / 2.5) * zp
    quantity = (f_lambda * u.W / u.cm**2 / u.um).to(u.erg / u.s / u.cm**2 / u.AA)
    return np.asarray(
        quantity.to(u.mJy, equivalencies=u.spectral_density(lam * u.um)).value,
        dtype=float,
    )


def catalog_flux_mjy(ra, dec, wise_fits, mag_columns) -> np.ndarray:
    """1″ match onto AllWISE; DET≥2 & CLEAN==1 per band, else NaN."""
    from pathlib import Path

    ra = np.asarray(ra, dtype=float)
    dec = np.asarray(dec, dtype=float)
    n = ra.size
    flux = np.full((n, 4), np.nan)
    path = Path(wise_fits)
    if n == 0 or not path.is_file():
        return flux
    wise = Table.read(path)
    if "MATCH_FLAG" in wise.colnames:
        wise = wise[np.asarray(wise["MATCH_FLAG"]) == 1]
    if len(wise) == 0:
        return flux
    src = SkyCoord(ra=ra, dec=dec, unit="deg", frame="icrs")
    cat = SkyCoord(ra=wise["RA"], dec=wise["DEC"], unit="deg", frame="icrs")
    idx, d2d, _ = src.match_to_catalog_sky(cat)
    matched = d2d.arcsec < WISE_MATCH_ARCSEC
    cols = list(mag_columns)
    if len(cols) != 4:
        raise ValueError(f"need 4 mag columns, got {cols}")
    for band, column in enumerate(cols):
        mag = np.full(n, np.nan)
        det = np.full(n, np.nan)
        clean = np.full(n, np.nan)
        mag[matched] = np.asarray(wise[column], dtype=float)[idx[matched]]
        det[matched] = np.asarray(wise[f"W{band + 1}_DET_FLAG"], dtype=float)[
            idx[matched]
        ]
        clean[matched] = np.asarray(wise[f"W{band + 1}_CLEAN_FLAG"], dtype=float)[
            idx[matched]
        ]
        ok = matched & w3_det_clean(det, clean) & np.isfinite(mag)
        if ok.any():
            flux[ok, band] = vega_mag_to_mjy(mag[ok], band)
    return flux


def weighted_catalog_mean(flux, log_lbol) -> float:
    mean, _sem = weighted_catalog_mean_sem(flux, log_lbol)
    return mean


def weighted_catalog_mean_sem(flux, log_lbol) -> tuple[float, float]:
    """Inverse-Lbol mean and a weighted SEM of finite catalog fluxes."""
    flux = np.asarray(flux, dtype=float)
    w = inverse_lbol_weights(log_lbol)
    ok = np.isfinite(flux) & np.isfinite(w) & (w > 0)
    if not ok.any():
        return float("nan"), float("nan")
    ww, ff = w[ok], flux[ok]
    wsum = float(np.sum(ww))
    mean = float(np.sum(ww * ff) / wsum)
    var = float(np.sum(ww * (ff - mean) ** 2) / wsum)
    n = int(ok.sum())
    sem = float(np.sqrt(var / max(n, 1)))
    if not np.isfinite(sem) or sem <= 0:
        sem = 0.1 * abs(mean) if np.isfinite(mean) else float("nan")
    return mean, sem


def w3_cal_factors(stack_flux, catalog_flux) -> np.ndarray:
    """Per-bin catalog / stack. Median should be ~1.018 and flat across bins."""
    stack_flux = np.asarray(stack_flux, dtype=float)
    catalog_flux = np.asarray(catalog_flux, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return catalog_flux / stack_flux
