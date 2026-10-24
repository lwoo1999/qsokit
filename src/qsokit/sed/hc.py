"""Hot+cold dust + disk + SMC. CF uses the dust-only 1–3 μm integral."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import scipy.optimize as opt

from qsokit.sed.models import (
    blackbody,
    disk_powlaw,
    dust_models,
    ec,
    ec_lambda_low,
    trapz_compat,
)
from qsokit.sed.prepare import prepare_data_from_lyke20

PrepareFn = Callable[[dict], tuple]


def get_sed(dust_model, params):
    disk_amp, dust_temp, dust_lbol, av, cold_dust = params
    disk_amp = 10**disk_amp
    dust_lbol = 10**dust_lbol
    cold_dust = 10**cold_dust

    def sed(x):
        bb = blackbody(x, dust_temp, dust_lbol)
        pl = disk_powlaw(x, disk_amp)
        cd = cold_dust * dust_model(x)
        ext = np.exp(ec(x) * av)
        return (bb + pl + cd) * ext

    return sed


def get_dust_sed(dust_model, params):
    """Hot+cold dust only (no disk), for L_dust(1–3 μm)."""
    _disk_amp, dust_temp, dust_lbol, av, cold_dust = params
    dust_lbol = 10**dust_lbol
    cold_dust = 10**cold_dust

    def sed(x):
        bb = blackbody(x, dust_temp, dust_lbol)
        cd = cold_dust * dust_model(x)
        ext = np.exp(ec(x) * av)
        return (bb + cd) * ext

    return sed


def integrate_dust_luminosity(
    dust_model, params, lam_lo: float = 1.0, lam_hi: float = 3.0, n: int = 200
):
    """L = ∫ L_λ dλ = ∫ (λL_λ) dλ/λ over rest-frame [lam_lo, lam_hi] μm.

    ``sed(x)`` is λL_λ, so the integrand is sed(x)/x, not sed(x).
    """
    sed = get_dust_sed(dust_model, params)
    x = np.linspace(lam_lo, lam_hi, n)
    return trapz_compat(sed(x) / x, x=x)


def get_band(dust_model, params):
    sed = get_sed(dust_model, params)

    @np.vectorize
    def band(rsr, wavelength):
        return wavelength * trapz_compat(rsr.ys * sed(rsr.xs) / rsr.xs, x=rsr.xs)

    return band


def get_residual(dust_model, rsr, wavelength, lum, lum_unc):
    def residual(params):
        band = get_band(dust_model, params)
        return sum(((np.log10(band(rsr, wavelength)) - lum) / lum_unc) ** 2)

    return residual


INITIAL_PARAMS = [
    np.log10(0.5e46),
    1500.0,
    np.log10(5e45),
    -0.2,
    np.log10(1e46),
]

BOUNDS = opt.Bounds(
    [-np.inf, 500.0, -np.inf, -np.inf, -np.inf],
    [np.inf, 2000.0, np.inf, 0.5, np.inf],
)


def fit(data: dict, *, cosmo, prepare: PrepareFn | None = None):
    if prepare is None:

        def prepare(row, _cosmo=cosmo):
            return prepare_data_from_lyke20(row, cosmo=_cosmo)

    rsr, wavelength, lum, lum_unc = prepare(data)
    cond_ec = np.asarray(wavelength) > ec_lambda_low
    rsr = np.array(rsr, dtype=object)[cond_ec]
    wavelength = np.array(wavelength)[cond_ec]
    lum = np.array(lum)[cond_ec]
    lum_unc = np.array(lum_unc)[cond_ec]
    nband = len(lum)
    res = np.inf
    ret = None
    mod = None
    for i, dust_model in enumerate(dust_models):
        residual = get_residual(dust_model, rsr, wavelength, lum, lum_unc)
        opt_res = opt.minimize(residual, INITIAL_PARAMS, bounds=BOUNDS)
        if opt_res.fun < res:
            res = opt_res.fun
            ret = opt_res.x
            mod = i
    return ret, res, mod, nband


def fit_for_storage(data: dict, *, cosmo, prepare: PrepareFn | None = None):
    """[disk_amp, dust_temp, dust_lbol, av_smc, cold_dust, chi2, dust_model, nband]."""
    ret, res, mod, nband = fit(data, cosmo=cosmo, prepare=prepare)
    return np.append(ret, [res, mod, nband])
