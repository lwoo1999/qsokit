"""Disk, hot blackbody, CLUMPY cool-dust templates, SMC extinction.

Polar-dust templates are a non-goal and are not loaded.
"""

from __future__ import annotations

import io
from importlib.resources import files

import numpy as np
from scipy import integrate
from scipy.interpolate import interp1d

_trapz_impl = getattr(integrate, "trapezoid", None) or integrate.trapz


def trapz_compat(y, x):
    return _trapz_impl(y, x=x)


def _read_asset(*parts: str) -> bytes:
    # Packaged next to this module. A Traversable is not always a filesystem path.
    return files("qsokit.assets").joinpath(*parts).read_bytes()


def _load_templates():
    smc = np.loadtxt(io.BytesIO(_read_asset("model", "smc")))
    ec_fn = interp1d(1 / smc[:, 0], smc[:, 1], bounds_error=False, fill_value=0)
    ec_lambda_low = float(np.min(1 / smc[:, 0]))

    disk = np.loadtxt(io.BytesIO(_read_asset("model", "disk")))
    disk_spec = interp1d(disk[0], disk[1], kind="cubic")

    wav = np.genfromtxt(io.BytesIO(_read_asset("model", "dust", "wavelength.csv")))
    dust = [
        interp1d(
            wav,
            np.genfromtxt(io.BytesIO(_read_asset("model", "dust", f"model{i}.csv"))),
            kind="cubic",
        )
        for i in (1, 2, 3)
    ]
    return ec_fn, ec_lambda_low, disk, disk_spec, dust


_ec, ec_lambda_low, _disk_powlaw_data, _disk_spec, dust_models = _load_templates()


def ec(x):
    """SMC A(λ)/A(V) as a function of rest-frame wavelength in μm."""
    return _ec(x)


def disk_powlaw_(x):
    if x > _disk_powlaw_data[0, 0]:
        return _disk_powlaw_data[1, 0] - x + _disk_powlaw_data[0, 0]
    if x < _disk_powlaw_data[0, -1]:
        return _disk_powlaw_data[1, -1]
    return _disk_spec(x)


@np.vectorize
def disk_powlaw(x, amp):
    return amp * 10 ** disk_powlaw_(np.log10(x))


def blackbody(x, temp, lbol):
    """λL_λ of a normalised blackbody. ``x`` is rest-frame μm."""
    x = np.asarray(x, dtype=float)
    h = 6.626e-34
    k = 1.381e-23
    c = 299792458
    sigma = 5.6704e-8
    lam = x * 1e-6
    b_lambda = (2 * h * c**2 / lam**5) / (np.exp(h * c / lam / k / temp) - 1)
    bb = np.pi * b_lambda * lbol / sigma / temp**4
    bb *= 1e-6 * x
    return bb
