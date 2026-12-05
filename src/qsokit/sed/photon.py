"""Native photon-counting band kernels. Flat Fν mean is ∫ Fν R dλ/λ / ∫ R dλ/λ.

Does not use ``sed.filters.RSR.normalise`` (that is ∫R dλ). Control filters
stay untouched.
"""

from __future__ import annotations

from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path

import numpy as np
from scipy.integrate import trapezoid

from qsokit.constants import (
    AB_FNU_JY,
    AB_NMGY_CGS,
    C_CM_S,
    CM_PER_MPC,
    WISE_FLAT_FNU_JY,
)
from qsokit.errors import ContractError
from qsokit.sed.linear import ALLOWED_NONIR_BANDS


def _trapz(y, x) -> float:
    return float(trapezoid(np.asarray(y, dtype=float), np.asarray(x, dtype=float)))


@dataclass(frozen=True, slots=True)
class PhotonKernel:
    name: str
    wavelength_um: np.ndarray
    response: np.ndarray
    zeropoint_jy: float

    def __post_init__(self) -> None:
        lam = np.asarray(self.wavelength_um, dtype=float)
        resp = np.asarray(self.response, dtype=float)
        if lam.ndim != 1 or resp.shape != lam.shape or lam.size < 2:
            raise ContractError(f"{self.name} RSR shape mismatch")
        if not np.isfinite(lam).all() or not np.isfinite(resp).all():
            raise ContractError(f"{self.name} RSR must be finite")
        if np.any(lam <= 0):
            raise ContractError(f"{self.name} wavelength must be > 0")
        if np.any(np.diff(lam) <= 0):
            raise ContractError(f"{self.name} wavelength must increase")
        if not np.isfinite(self.zeropoint_jy) or self.zeropoint_jy <= 0:
            raise ContractError(f"{self.name} zeropoint_jy must be > 0")
        resp = np.clip(resp, 0.0, None)
        if _trapz(resp / lam, lam) <= 0:
            raise ContractError(f"{self.name} photon kernel has zero weight")
        object.__setattr__(self, "wavelength_um", lam)
        object.__setattr__(self, "response", resp)

    @property
    def pivot_um(self) -> float:
        """Photon Fν pivot: sqrt(∫ λ R dλ / ∫ R/λ dλ)."""
        lam = self.wavelength_um
        resp = self.response
        den = _trapz(resp / lam, lam)
        num = _trapz(lam * resp, lam)
        if den <= 0 or num <= 0:
            raise ContractError(f"{self.name} photon kernel has zero weight")
        return float(np.sqrt(num / den))

    def mean_fnu(self, wavelength_um, fnu) -> float:
        lam_in = np.asarray(wavelength_um, dtype=float)
        fnu_in = np.asarray(fnu, dtype=float)
        if lam_in.shape != fnu_in.shape:
            raise ContractError("wavelength and fnu length mismatch")
        if lam_in.ndim != 1 or lam_in.size < 2:
            raise ContractError("mean_fnu wavelength must be a 1-d grid")
        if not np.isfinite(lam_in).all() or not np.isfinite(fnu_in).all():
            raise ContractError("mean_fnu inputs must be finite")
        if np.any(lam_in <= 0) or np.any(np.diff(lam_in) <= 0):
            raise ContractError("mean_fnu wavelength must be strictly increasing")
        lam = self.wavelength_um
        resp = self.response
        sampled = np.interp(lam, lam_in, fnu_in, left=np.nan, right=np.nan)
        if not np.isfinite(sampled).all():
            raise ContractError(f"{self.name} spectrum does not cover the RSR")
        den = _trapz(resp / lam, lam)
        if den <= 0:
            raise ContractError(f"{self.name} photon kernel has zero weight")
        return _trapz(sampled * resp / lam, lam) / den


def _load_xy(
    path: Path, *, wave_scale: float, response_col: int
) -> tuple[np.ndarray, np.ndarray]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        parts = stripped.split()
        if len(parts) <= response_col:
            raise ContractError(f"{path.name} missing column {response_col + 1}")
        rows.append((float(parts[0]), float(parts[response_col])))
    if len(rows) < 2:
        raise ContractError(f"{path.name} has too few RSR points")
    arr = np.asarray(rows, dtype=float)
    return arr[:, 0] / wave_scale, arr[:, 1]


def load_asset_rsr(
    name: str, *, response_col: int, wave_scale: float = 1e4
) -> tuple[np.ndarray, np.ndarray]:
    path = files("qsokit.assets").joinpath("rsr", name)
    return _load_xy(path, wave_scale=wave_scale, response_col=response_col)


def bass_g_kernel() -> PhotonKernel:
    lam, resp = load_asset_rsr("bass-g.txt", response_col=3)
    return PhotonKernel("bass_g", lam, resp, AB_FNU_JY)


def bass_r_kernel() -> PhotonKernel:
    lam, resp = load_asset_rsr("bass-r.txt", response_col=3)
    return PhotonKernel("bass_r", lam, resp, AB_FNU_JY)


def mzls_z_kernel() -> PhotonKernel:
    lam, resp = load_asset_rsr("kpzdccdcorr3.txt", response_col=1)
    return PhotonKernel("mzls_z", lam, resp, AB_FNU_JY)


def refuse_naked_mzls_filter(path: Path) -> None:
    if Path(path).name == "kpzd.txt":
        raise ContractError("naked kpzd.txt is not the MzLS total response")


def _data_rsr(rel: str, *, wave_scale: float) -> tuple[np.ndarray, np.ndarray]:
    path = files("qsokit.assets").joinpath("survey_rsr", *rel.split("/"))
    return _load_xy(path, wave_scale=wave_scale, response_col=1)


def sdss_ugriz_kernels() -> tuple[PhotonKernel, ...]:
    names = ("U", "G", "R", "I", "Z")
    return tuple(
        PhotonKernel(f"sdss_{n.lower()}", *_data_rsr(n, wave_scale=1e4), AB_FNU_JY)
        for n in names
    )


def decam_grz_kernels() -> tuple[PhotonKernel, ...]:
    return tuple(
        PhotonKernel(f"decam_{b}", *_data_rsr(f"decam/{b}", wave_scale=1e4), AB_FNU_JY)
        for b in ("g", "r", "z")
    )


def wise_kernels() -> tuple[PhotonKernel, ...]:
    return tuple(
        PhotonKernel(
            f"wise_w{i + 1}",
            *_data_rsr(f"W{i + 1}", wave_scale=1.0),
            float(WISE_FLAT_FNU_JY[i]),
        )
        for i in range(4)
    )


def nonir_kernel_map() -> dict[str, PhotonKernel]:
    """One PhotonKernel per allowed no-NIR band name."""
    sdss = sdss_ugriz_kernels()
    decam = decam_grz_kernels()
    wise = wise_kernels()
    mapping = {
        "sdss_u": sdss[0],
        "sdss_g": sdss[1],
        "sdss_r": sdss[2],
        "sdss_i": sdss[3],
        "sdss_z": sdss[4],
        "decam_g": decam[0],
        "decam_r": decam[1],
        "decam_z": decam[2],
        "bass_g": bass_g_kernel(),
        "bass_r": bass_r_kernel(),
        "mzls_z": mzls_z_kernel(),
        "wise_w1": wise[0],
        "wise_w2": wise[1],
        "wise_w3": wise[2],
        "wise_w4": wise[3],
    }
    if set(mapping) != set(ALLOWED_NONIR_BANDS):
        raise ContractError(
            f"kernel registry {sorted(mapping)} != {sorted(ALLOWED_NONIR_BANDS)}"
        )
    return mapping


def fnu_jy_from_lambda_l_lambda(s_erg_s, z: float, lambda_obs_um, *, cosmo):
    """Fν(λobs)=S(λobs/(1+z)) λobs / (4π DL² c). S is λrest L_λrest in erg/s."""
    if z <= 0 or not np.isfinite(z):
        raise ContractError("z must be finite and > 0")
    s = np.asarray(s_erg_s, dtype=float)
    lam_um = np.asarray(lambda_obs_um, dtype=float)
    dl_cm = float(cosmo.luminosity_distance(z).value) * CM_PER_MPC
    lam_cm = lam_um * 1e-4
    fnu_cgs = s * lam_cm / (4.0 * np.pi * dl_cm**2 * C_CM_S)
    return fnu_cgs / 1e-23


def line_band_fnu_nmgy(flux, rest_wavelength_angstrom, z, kernel: PhotonKernel):
    """AB-equivalent flat Fν (nanomaggy) of an emission line in a photon band.

    Photon-counting convention, matching the packaged total responses:
    ``<Fν> = F_line λ_obs R(λ_obs) / (c ∫ R dλ/λ)`` with the line treated as
    monochromatic at ``λ_obs = λ_rest (1 + z)``. ``flux`` is the observed
    integrated line flux in erg s⁻¹ cm⁻² (already extinction-corrected by the
    caller, in the same convention as the band photometry); the result is the
    flat-Fν AB nanomaggy value that would produce the same line counts.
    Outside the tabulated response the result is exactly zero. ``flux`` and
    ``z`` broadcast against each other.
    """
    f = np.asarray(flux, dtype=float)
    lam_rest = float(rest_wavelength_angstrom)
    zz = np.asarray(z, dtype=float)
    if not np.isfinite(lam_rest) or lam_rest <= 0:
        raise ContractError("rest wavelength must be finite and > 0")
    if not (np.isfinite(f) & (f >= 0)).all():
        raise ContractError("line flux must be finite and >= 0")
    if not (np.isfinite(zz) & (zz > 0)).all():
        raise ContractError("z must be finite and > 0")
    f, zz = np.broadcast_arrays(f, zz)
    lam = kernel.wavelength_um
    resp = kernel.response
    denom = _trapz(resp / lam, lam)
    lam_obs_um = lam_rest * (1.0 + zz) / 1e4
    sampled = np.interp(lam_obs_um, lam, resp, left=0.0, right=0.0)
    fnu_cgs = f * (lam_obs_um * 1e-4) * sampled / (C_CM_S * denom)
    return fnu_cgs / AB_NMGY_CGS
