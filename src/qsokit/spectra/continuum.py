"""Power-law + Fe II continuum under [O II] and [Ne V]. Port of qso_sfr.fit_ew."""

from __future__ import annotations

import numpy as np
from scipy.optimize import curve_fit

from qsokit.spectra.fe2 import fe2_optical, fe2_optical0, fe2_uv, fe2_uv0

OII_LO, OII_HI = 0.372, 0.374
NEV_LO, NEV_HI = 0.34, 0.345

# Continuum / Fe II sidebands in rest µm. Single source of truth: the fits
# below and the coverage audit both use these.
OII_CONT_BANDS = ((0.366, 0.37), (0.381, 0.383))
OII_FE2_BANDS = ((0.37, 0.372), (0.374, 0.378))
NEV_CONT_BANDS = ((0.222, 0.225), (0.351, 0.356))
NEV_FE2_UV0_BANDS = ((0.235, 0.24), (0.245, 0.27), (0.29, 0.31))
NEV_FE2_UV1_BANDS = ((0.33, 0.333), (0.336, 0.34), (0.345, 0.349))


def band_mask(wave, bands):
    """Strict ``lo < wave < hi`` over any of ``bands`` (rest-µm tuples)."""
    w = np.asarray(wave, dtype=float)
    mask = np.zeros(w.shape, dtype=bool)
    for lo, hi in bands:
        mask |= (w > lo) & (w < hi)
    return mask


def pow_law(x, a, b):
    return a * np.asarray(x, dtype=float) ** b


def fit_oii(cs):
    wave, flux, _err = cs
    cond_pow = band_mask(wave, OII_CONT_BANDS)
    a, b = curve_fit(pow_law, wave[cond_pow], flux[cond_pow], maxfev=10000)[0]
    cond_fe = band_mask(wave, OII_FE2_BANDS)
    residual = flux[cond_fe] - pow_law(wave[cond_fe], a, b)
    (aa,) = curve_fit(fe2_optical0, wave[cond_fe], residual, maxfev=10000)[0]
    aa, sigma = curve_fit(
        fe2_optical, wave[cond_fe], residual, p0=[aa, 0.001], maxfev=10000
    )[0]
    return a, b, aa, sigma


def fit_nev(cs):
    wave, flux, _err = cs
    cond_pow = band_mask(wave, NEV_CONT_BANDS)
    a, b = curve_fit(pow_law, wave[cond_pow], flux[cond_pow], maxfev=10000)[0]
    cond_fe0 = band_mask(wave, NEV_FE2_UV0_BANDS)
    cond_fe1 = band_mask(wave, NEV_FE2_UV1_BANDS)
    residual0 = flux[cond_fe0] - pow_law(wave[cond_fe0], a, b)
    (aa,) = curve_fit(
        fe2_uv0, wave[cond_fe0], residual0, p0=[1.775156112e9], maxfev=10000
    )[0]
    aa0, sigma = curve_fit(
        fe2_uv, wave[cond_fe0], residual0, p0=[aa, 0.001], maxfev=10000
    )[0]
    residual1 = flux[cond_fe1] - pow_law(wave[cond_fe1], a, b)
    (aa1,) = curve_fit(
        lambda x, amp: fe2_uv(x, amp, sigma),
        wave[cond_fe1],
        residual1,
        p0=[1.775156112e9],
        maxfev=10000,
    )[0]
    return a, b, aa0, aa1, sigma


def get_line_oii(cs, params):
    a, b, aa, sigma = params
    wave, flux, err = cs
    cond = (wave > OII_LO) & (wave < OII_HI)
    xx = wave[cond]
    yy = np.asarray(flux[cond], dtype=float) - (
        pow_law(xx, a, b) + fe2_optical(xx, aa, sigma)
    )
    return xx, yy, np.asarray(err[cond], dtype=float)


def get_line_nev(cs, params):
    a, b, _aa0, aa1, sigma = params
    wave, flux, err = cs
    cond = (wave > NEV_LO) & (wave < NEV_HI)
    xx = wave[cond]
    yy = np.asarray(flux[cond], dtype=float) - (
        pow_law(xx, a, b) + fe2_uv(xx, aa1, sigma)
    )
    return xx, yy, np.asarray(err[cond], dtype=float)
