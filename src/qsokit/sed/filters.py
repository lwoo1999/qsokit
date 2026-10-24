"""Photometric systems and RSR curves. The caller supplies the cosmology."""

from __future__ import annotations

import io
from dataclasses import dataclass
from importlib.resources import files

import numpy as np

from qsokit.sed.models import trapz_compat

_C_UM_S = 299792458000000.0
_CM_PER_MPC = 3.08568e24


def _survey_bytes(rel: str) -> bytes:
    return files("qsokit.assets").joinpath("survey_rsr", *rel.split("/")).read_bytes()


def _lum_distance_cm(z: float, *, cosmo) -> float:
    return float(cosmo.luminosity_distance(z).value) * _CM_PER_MPC


@dataclass
class RSR:
    xs: np.ndarray
    ys: np.ndarray

    def normalise(self) -> None:
        total = trapz_compat(self.ys, x=self.xs)
        self.ys = self.ys / total

    def redshift(self, z: float) -> RSR:
        return RSR(self.xs / (1 + z), self.ys * (1 + z))


def _load_rsr(rel: str, wave_scale: float) -> RSR:
    data = np.loadtxt(io.BytesIO(_survey_bytes(rel)))
    r = RSR(data[:, 0] / wave_scale, data[:, 1])
    r.normalise()
    return r


class _Ugriz:
    wavelength = np.array([0.3551, 0.4686, 0.6165, 0.7481, 0.8931])
    softening = np.array([1.4e-10, 0.9e-10, 1.2e-10, 1.8e-10, 7.4e-10])
    zeropoint = 3631e-23 * _C_UM_S / wavelength**2
    zeropoint_mjy = 3.631e6
    AB_correction = np.array([0.04, 0.0, 0.0, 0.0, -0.02])
    zeropoint_unc = np.array([1.35e-2, 0.9e-2, 0.9e-2, 0.9e-2, 1.35e-2])

    def __init__(self, *, cosmo):
        self.cosmo = cosmo
        self.rsr = [_load_rsr(name, 1e4) for name in ("U", "G", "R", "I", "Z")]

    def mag_to_lum(self, mag, mag_unc, z):
        dist = _lum_distance_cm(z, cosmo=self.cosmo)
        lum = (
            -(mag - self.AB_correction) / 2.5
            + np.log10(self.zeropoint)
            + np.log10(self.wavelength)
            + np.log10(4 * np.pi * dist**2)
        )
        lum_unc = np.sqrt((mag_unc / 2.5) ** 2 + (self.zeropoint_unc / np.log(10)) ** 2)
        return lum, lum_unc


class _Wise:
    wavelength = np.array([3.4, 4.6, 12.0, 22.0])
    zeropoint = np.array([8.1787e-15, 2.4150e-15, 6.5151e-17, 5.0901e-18])
    zeropoint_unc = (
        np.array([1.2118e-16, 3.5454e-17, 9.8851e-19, 1.0783e-19]) / zeropoint
    )
    zeropoint_mjy = np.array([309540.0, 171787.0, 31674.0, 8363.0])
    zeropoint_mjy_unc = np.array([4582.0, 2516.0, 450.0, 124.0]) / zeropoint_mjy

    def __init__(self, *, cosmo):
        self.cosmo = cosmo
        self.rsr = [_load_rsr(name, 1.0) for name in ("W1", "W2", "W3", "W4")]

    def mag_to_lum(self, mag, mag_unc, z):
        dist = _lum_distance_cm(z, cosmo=self.cosmo)
        lum = (
            -mag / 2.5
            + np.log10(self.zeropoint)
            + np.log10(self.wavelength)
            + np.log10(4 * np.pi * dist**2)
            + 7
        )
        lum_unc = np.sqrt((mag_unc / 2.5) ** 2 + (self.zeropoint_unc / np.log(10)) ** 2)
        return lum, lum_unc


wave_decam = np.array([0.4819, 0.6417, 0.7811, 0.9289])
zeropoint_decam = 3631e-23 * _C_UM_S / wave_decam**2
zeropoint_decam_unc = np.full(4, 0.9e-2)
ukidss_zp_jy = np.array([2026.0, 1530.0, 1019.0, 631.0])
wave_ukidss = np.array([1.0305, 1.2483, 1.6313, 2.2010])
freq_ukidss = _C_UM_S / wave_ukidss

_rsr_decam: list[RSR] | None = None
_rsr_ukidss: list[RSR] | None = None


def get_rsr_decam() -> list[RSR]:
    global _rsr_decam
    if _rsr_decam is None:
        _rsr_decam = [_load_rsr(f"decam/{b}", 1e4) for b in ("g", "r", "i", "z")]
    return _rsr_decam


def get_rsr_ukidss() -> list[RSR]:
    global _rsr_ukidss
    if _rsr_ukidss is None:
        _rsr_ukidss = [_load_rsr(f"ukidss/{b}", 1e3) for b in ("Y", "J", "H", "K")]
    return _rsr_ukidss


def decam_mag_to_lum(mag, mag_unc, z, *, cosmo):
    dist = _lum_distance_cm(z, cosmo=cosmo)
    lum = (
        -mag / 2.5
        + np.log10(zeropoint_decam)
        + np.log10(wave_decam)
        + np.log10(4 * np.pi * dist**2)
    )
    lum_unc = np.sqrt((mag_unc / 2.5) ** 2 + (zeropoint_decam_unc / np.log(10)) ** 2)
    return lum, lum_unc
