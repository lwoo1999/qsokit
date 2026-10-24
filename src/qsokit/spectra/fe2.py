"""IWZ1 + Tsuzuki06 Fe II templates. Loaded on first use, not at import."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.interpolate import interp1d
from scipy.signal import convolve
from scipy.stats import norm

from qsokit.spectra._assets import packaged_template

_STATE: dict = {
    "iwz1": None,
    "iwz1_wav": None,
    "tsuzuki": None,
    "tsuzuki_wav": None,
    "interp0": None,
    "interp0_uv": None,
    "cache": {},
    "cache_uv": {},
}


def template_paths() -> tuple[Path, Path]:
    names = ("iwz1.fit", "uvtemp.tab")
    return packaged_template(names[0]), packaged_template(names[1])


def templates_available() -> bool:
    a, b = template_paths()
    return a.is_file() and b.is_file()


def convolve_gauss(fe2_wav, fe2, sigma):
    delta_l = float(fe2_wav[1] - fe2_wav[0])
    x = np.arange(-10.0 * sigma, 10.0 * sigma, delta_l)
    if x.size < 3:
        x = np.array([-delta_l, 0.0, delta_l])
    kernel = norm.pdf(x, 0.0, sigma)
    kernel /= kernel.sum()
    return convolve(fe2, kernel, mode="same")


def _ensure():
    if _STATE["iwz1"] is not None:
        return
    from astropy.io import fits

    iwz1_path, uv_path = template_paths()
    if not iwz1_path.is_file() or not uv_path.is_file():
        raise FileNotFoundError(f"Fe II templates missing: {iwz1_path} / {uv_path}.")
    with fits.open(iwz1_path) as hdul:
        iwz1 = np.asarray(hdul[0].data, dtype=float)
    wav = np.arange(0.3535, 0.7535, 0.0001)
    tmp = np.loadtxt(uv_path)
    _STATE["iwz1"] = iwz1
    _STATE["iwz1_wav"] = wav[: len(iwz1)] if wav.size != iwz1.size else wav
    _STATE["tsuzuki"] = np.asarray(tmp[:, 1], dtype=float)
    _STATE["tsuzuki_wav"] = np.asarray(tmp[:, 0], dtype=float) / 1e4
    _STATE["interp0"] = interp1d(
        _STATE["iwz1_wav"], _STATE["iwz1_wav"] * _STATE["iwz1"]
    )
    _STATE["interp0_uv"] = interp1d(
        _STATE["tsuzuki_wav"], _STATE["tsuzuki_wav"] * _STATE["tsuzuki"]
    )


def set_templates_for_tests(iwz1, iwz1_wav, tsuzuki, tsuzuki_wav) -> None:
    """Inject arrays so continuum tests do not need the FITS templates."""
    _STATE["iwz1"] = np.asarray(iwz1, dtype=float)
    _STATE["iwz1_wav"] = np.asarray(iwz1_wav, dtype=float)
    _STATE["tsuzuki"] = np.asarray(tsuzuki, dtype=float)
    _STATE["tsuzuki_wav"] = np.asarray(tsuzuki_wav, dtype=float)
    _STATE["interp0"] = interp1d(
        _STATE["iwz1_wav"], _STATE["iwz1_wav"] * _STATE["iwz1"]
    )
    _STATE["interp0_uv"] = interp1d(
        _STATE["tsuzuki_wav"], _STATE["tsuzuki_wav"] * _STATE["tsuzuki"]
    )
    _STATE["cache"] = {}
    _STATE["cache_uv"] = {}


def _interp(sigma: float, *, uv: bool):
    _ensure()
    key = round(float(sigma), 10)
    cache = _STATE["cache_uv"] if uv else _STATE["cache"]
    if key not in cache:
        wav = _STATE["tsuzuki_wav"] if uv else _STATE["iwz1_wav"]
        flux = _STATE["tsuzuki"] if uv else _STATE["iwz1"]
        conv = convolve_gauss(wav, flux, sigma)
        cache[key] = interp1d(wav, conv * wav)
    return cache[key]


def fe2_optical(x, amp, sigma):
    return amp * _interp(sigma, uv=False)(x)


def fe2_optical0(x, amp):
    _ensure()
    return amp * _STATE["interp0"](x)


def fe2_uv(x, amp, sigma):
    return amp * _interp(sigma, uv=True)(x)


def fe2_uv0(x, amp):
    _ensure()
    return amp * _STATE["interp0_uv"](x)
