"""Linear flux conversions and SourceId photometry records.

Independent of ``sed.prepare`` / ``sed.filters`` / ``sed.hc``. Those modules
keep the control (from_fits) calibration. This layer stores statistical
sigma and an optional calibration fraction separately; it does not fold the
legacy zeropoint term into ``sigma_stat`` and does not drop it. The fitter
must say whether χ² uses ``sigma_stat`` or
``hypot(sigma_stat, cal_frac * |fnu|)``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from qsokit.constants import (
    ALLWISE_DN_MAGZP,
    CAL_VERSION_ALLWISE,
    CAL_VERSION_DESI,
    CAL_VERSION_DESI_BL_W12,
    CAL_VERSION_LS_DR9_W12,
    CAL_VERSION_LS_DR9_W34,
    CAL_VERSION_SDSS,
    CAL_VERSION_UNWISE,
    DESI_A_OVER_EBV,
    DESI_CAL_FRAC,
    LS_DR9_W12_VEGA_TO_AB,
    NMGY_TO_JY_AB,
    SDSS_AB_OFFSET,
    SDSS_CAL_FRAC,
    UNWISE_VEGA_MAGZP,
    WISE_CAL_FRAC,
    WISE_FLAT_FNU_JY,
)
from qsokit.errors import ContractError
from qsokit.ids import SourceId, as_source_id

LS_RELEASE_DECAM = frozenset({9010, 9012})
LS_RELEASE_BASS_MZLS = frozenset({9011})
SDSS_BANDS = ("sdss_u", "sdss_g", "sdss_r", "sdss_i", "sdss_z")
DECAM_BANDS = ("decam_g", "decam_r", "decam_z")
BASS_MZLS_BANDS = ("bass_g", "bass_r", "mzls_z")
ALLOWED_OPTICAL_BANDS = frozenset(SDSS_BANDS + DECAM_BANDS + BASS_MZLS_BANDS)
ALLOWED_W12_BANDS = frozenset({"wise_w1", "wise_w2"})
ALLOWED_W34_BANDS = frozenset({"wise_w3", "wise_w4"})
ALLOWED_NONIR_BANDS = ALLOWED_OPTICAL_BANDS | ALLOWED_W12_BANDS | ALLOWED_W34_BANDS
W12_SOURCES = frozenset({"unwise_catalog", "desi_bl_vega", "ls_dr9_tractor"})
W34_SOURCES = frozenset({"allwise_dn", "ls_dr9_tractor"})
ALLWISE_QPH_OK = frozenset({"A", "B", "C", "U"})
CHI2_ERROR_POLICY = (
    "prepare stores sigma_stat and optional cal_frac separately; "
    "the fitter must declare whether chi2 uses sigma_stat or "
    "hypot(sigma_stat, cal_frac*|fnu_jy|). Do not mix here."
)
Kind = Literal["gaussian", "upper_limit", "blend_upper"]
CENSORED_KINDS = frozenset({"upper_limit", "blend_upper"})


def sigma_for_chi2(meas: BandMeasurement, *, include_cal: bool) -> float:
    """Fitter-facing error. Prepare never chooses this."""
    if not include_cal or meas.cal_frac is None:
        return float(meas.sigma_stat_jy)
    return float(np.hypot(meas.sigma_stat_jy, meas.cal_frac * abs(meas.fnu_jy)))


def unwise_raw_scale_jy(band_idx: int) -> float:
    """Jy per unWISE catalog flux unit (Vega MAGZP=22.5, flat Fν)."""
    if band_idx not in (0, 1):
        raise ContractError("unWISE catalog scale is only defined for W1/W2")
    return float(WISE_FLAT_FNU_JY[band_idx]) * 10.0 ** (-0.4 * UNWISE_VEGA_MAGZP)


def allwise_dn_scale_jy(band_idx: int) -> float:
    """Jy per AllWISE raw DN (signed)."""
    if band_idx not in range(4):
        raise ContractError(f"AllWISE band_idx {band_idx} not in 0..3")
    return float(WISE_FLAT_FNU_JY[band_idx]) * 10.0 ** (
        -0.4 * ALLWISE_DN_MAGZP[band_idx]
    )


def unwise_raw_to_jy(flux, band_idx: int):
    return np.asarray(flux, dtype=float) * unwise_raw_scale_jy(band_idx)


def unwise_vega_mag_to_jy(mag, band_idx: int):
    mag = np.asarray(mag, dtype=float)
    return np.power(10.0, -0.4 * mag) * float(WISE_FLAT_FNU_JY[band_idx])


def allwise_dn_to_jy(dn, band_idx: int):
    return np.asarray(dn, dtype=float) * allwise_dn_scale_jy(band_idx)


def _broadcast_phot(*arrays):
    converted = [np.asarray(a, dtype=float) for a in arrays]
    try:
        return tuple(np.broadcast_arrays(*converted))
    except ValueError as exc:
        raise ContractError("photometry array shape mismatch") from exc


def _require_scalar(value, name: str) -> float:
    arr = np.asarray(value, dtype=float)
    if arr.shape != ():
        raise ContractError(f"{name} must be a scalar; got shape {arr.shape}")
    return float(arr)


def sdss_psfflux_to_jy(flux_nmgy, ivar, extinction, *, band_idx: int):
    """AB nMgy + EXTINCTION + AB offset → Jy. Statistical sigma only."""
    if band_idx not in range(5):
        raise ContractError(f"SDSS band_idx {band_idx} not in 0..4")
    flux, ivar_a, a_band = _broadcast_phot(flux_nmgy, ivar, extinction)
    delta = SDSS_AB_OFFSET[band_idx]
    scale = np.power(10.0, 0.4 * (a_band - delta))
    fnu = flux * NMGY_TO_JY_AB * scale
    ok = np.isfinite(flux) & np.isfinite(ivar_a) & (ivar_a > 0) & np.isfinite(scale)
    sigma = np.full(fnu.shape, np.nan)
    sigma[ok] = (1.0 / np.sqrt(ivar_a[ok])) * NMGY_TO_JY_AB * scale[ok]
    return fnu, sigma, ok


def desi_flux_to_jy(flux_nmgy, ivar, ebv, *, band: str):
    """Legacy Surveys AB nMgy + SFD EBV * official DECam A/E(B-V)."""
    if band not in DESI_A_OVER_EBV:
        raise ContractError(f"DESI optical band {band!r} not in g/r/z")
    flux, ivar_a, ebv_a = _broadcast_phot(flux_nmgy, ivar, ebv)
    a_band = float(DESI_A_OVER_EBV[band]) * ebv_a
    scale = np.power(10.0, 0.4 * a_band)
    fnu = flux * NMGY_TO_JY_AB * scale
    ok = np.isfinite(flux) & np.isfinite(ivar_a) & (ivar_a > 0) & np.isfinite(scale)
    sigma = np.full(fnu.shape, np.nan)
    sigma[ok] = (1.0 / np.sqrt(ivar_a[ok])) * NMGY_TO_JY_AB * scale[ok]
    return fnu, sigma, ok


def ls_release(ls_id) -> int:
    return int(ls_id) >> 40


def optical_system(ls_id) -> str:
    rel = ls_release(ls_id)
    if rel in LS_RELEASE_DECAM:
        return "decam"
    if rel in LS_RELEASE_BASS_MZLS:
        return "bass_mzls"
    raise ContractError(f"unknown LS release {rel} from ls_id={ls_id}")


def allwise_band_usable(*, flux, sigma, ph_qual: str, cc_flags: str, band_idx: int):
    """Usable iff finite signed flux, sigma>0, QPH in ABCU, and CC='0'.

    Empty or truncated quality strings are not clean. QPH=U with real sigma
    is Gaussian, not an upper limit. Never invent a limit.
    """
    if band_idx not in range(4):
        raise ContractError(f"AllWISE band_idx {band_idx} not in 0..3")
    if not np.isfinite(flux) or not np.isfinite(sigma) or float(sigma) <= 0:
        return False
    qph = str(ph_qual or "")
    flags = str(cc_flags or "")
    if len(qph) <= band_idx or len(flags) <= band_idx:
        return False
    if qph[band_idx].upper() not in ALLWISE_QPH_OK:
        return False
    if flags[band_idx] != "0":
        return False
    return True


@dataclass(frozen=True, slots=True)
class BandMeasurement:
    """One native band, keyed later by SourceId. No fabricated limits."""

    band: str
    fnu_jy: float
    sigma_stat_jy: float
    cal_version: str
    source: str
    kind: Kind = "gaussian"
    cal_frac: float | None = None
    ph_qual: str | None = None
    cc_flag: str | None = None
    limit_nsigma: float | None = None

    def __post_init__(self) -> None:
        if self.kind not in ("gaussian", "upper_limit", "blend_upper"):
            raise ContractError(f"unsupported kind {self.kind!r}")
        if self.kind == "upper_limit":
            if (
                self.limit_nsigma is None
                or not np.isfinite(self.limit_nsigma)
                or self.limit_nsigma <= 0
            ):
                raise ContractError(f"{self.band} upper_limit needs limit_nsigma > 0")
        elif self.limit_nsigma is not None:
            raise ContractError(f"{self.band} limit_nsigma only applies to upper_limit")
        if not np.isfinite(self.fnu_jy):
            raise ContractError(f"{self.band} fnu_jy is not finite")
        if not np.isfinite(self.sigma_stat_jy) or self.sigma_stat_jy <= 0:
            raise ContractError(f"{self.band} needs finite sigma_stat > 0")
        if self.cal_frac is not None and (
            not np.isfinite(self.cal_frac) or self.cal_frac < 0
        ):
            raise ContractError(f"{self.band} cal_frac must be finite >= 0")


@dataclass(frozen=True, slots=True)
class SourcePhotometry:
    source_id: str
    z: float
    bands: tuple[BandMeasurement, ...]
    chi2_error_policy: str = CHI2_ERROR_POLICY

    def __post_init__(self) -> None:
        as_source_id(self.source_id)
        if not np.isfinite(self.z) or self.z <= 0:
            raise ContractError("z must be finite and > 0")
        names = [b.band for b in self.bands]
        if len(names) != len(set(names)):
            raise ContractError(f"duplicate band in {self.source_id}")
        unknown = [n for n in names if n not in ALLOWED_NONIR_BANDS]
        if unknown:
            raise ContractError(
                f"band {unknown[0]!r} is not in the no-NIR set "
                f"{sorted(ALLOWED_NONIR_BANDS)}"
            )


def _gaussian(
    band: str,
    fnu,
    sigma,
    *,
    cal_version: str,
    source: str,
    cal_frac: float | None,
    ph_qual: str | None = None,
    cc_flag: str | None = None,
) -> BandMeasurement | None:
    if not np.isfinite(fnu) or not np.isfinite(sigma) or float(sigma) <= 0:
        return None
    return BandMeasurement(
        band=band,
        fnu_jy=float(fnu),
        sigma_stat_jy=float(sigma),
        cal_version=cal_version,
        source=source,
        cal_frac=None if cal_frac is None else float(cal_frac),
        ph_qual=ph_qual,
        cc_flag=cc_flag,
    )


def sdss_optical_bands(
    *,
    psfflux,
    psfflux_ivar,
    extinction,
) -> tuple[BandMeasurement, ...]:
    flux = np.asarray(psfflux, dtype=float)
    ivar = np.asarray(psfflux_ivar, dtype=float)
    ext = np.asarray(extinction, dtype=float)
    if flux.shape != (5,) or ivar.shape != (5,) or ext.shape != (5,):
        raise ContractError("SDSS PSFFLUX/IVAR/EXTINCTION must have length 5")
    out: list[BandMeasurement] = []
    for i, name in enumerate(SDSS_BANDS):
        fnu, sigma, ok = sdss_psfflux_to_jy(flux[i], ivar[i], ext[i], band_idx=i)
        if not bool(ok):
            continue
        row = _gaussian(
            name,
            fnu,
            sigma,
            cal_version=CAL_VERSION_SDSS,
            source="dr16q_psfflux",
            cal_frac=SDSS_CAL_FRAC[i],
        )
        if row is not None:
            out.append(row)
    return tuple(out)


def desi_optical_bands(
    *,
    flux_g,
    flux_r,
    flux_z,
    ivar_g,
    ivar_r,
    ivar_z,
    ebv,
    ls_id,
) -> tuple[BandMeasurement, ...]:
    system = optical_system(ls_id)
    names = (
        {"g": "decam_g", "r": "decam_r", "z": "decam_z"}
        if system == "decam"
        else {"g": "bass_g", "r": "bass_r", "z": "mzls_z"}
    )
    out: list[BandMeasurement] = []
    ebv_s = _require_scalar(ebv, "ebv")
    for band, flux, ivar in (
        ("g", flux_g, ivar_g),
        ("r", flux_r, ivar_r),
        ("z", flux_z, ivar_z),
    ):
        flux_s = _require_scalar(flux, f"FLUX_{band}")
        ivar_s = _require_scalar(ivar, f"FLUX_IVAR_{band}")
        fnu, sigma, ok = desi_flux_to_jy(flux_s, ivar_s, ebv_s, band=band)
        if not bool(ok):
            continue
        row = _gaussian(
            names[band],
            fnu,
            sigma,
            cal_version=CAL_VERSION_DESI,
            source="ls_flux",
            cal_frac=DESI_CAL_FRAC,
        )
        if row is not None:
            out.append(row)
    return tuple(out)


def unwise_w12_bands(
    *, w1_flux, w1_ivar, w2_flux, w2_ivar
) -> tuple[BandMeasurement, ...]:
    """SDSS catalog unWISE raw flux (Vega MAGZP=22.5). Not DESI BL mag."""
    out: list[BandMeasurement] = []
    for idx, flux, ivar, name in (
        (0, w1_flux, w1_ivar, "wise_w1"),
        (1, w2_flux, w2_ivar, "wise_w2"),
    ):
        flux_s = _require_scalar(flux, name)
        ivar_s = _require_scalar(ivar, f"{name}_ivar")
        if not np.isfinite(flux_s) or not np.isfinite(ivar_s) or ivar_s <= 0:
            continue
        scale = unwise_raw_scale_jy(idx)
        row = _gaussian(
            name,
            flux_s * scale,
            (1.0 / np.sqrt(ivar_s)) * scale,
            cal_version=CAL_VERSION_UNWISE,
            source="unwise_catalog",
            cal_frac=WISE_CAL_FRAC[idx],
        )
        if row is not None:
            out.append(row)
    return tuple(out)


def ls_dr9_w12_bands(
    *, w1_flux, w1_ivar, w2_flux, w2_ivar
) -> tuple[BandMeasurement, ...]:
    """LS DR9 tractor W1/W2 (AB nmgy; unWISE forced photometry) -> Jy.

    AB nmgy x 10**(0.4 * LS_DR9_W12_VEGA_TO_AB) recovers unWISE Vega nmgy
    (legacypipe's exact offsets), then the same flat-Fnu Vega zero points as
    ``unwise_w12_bands``. Statistical sigma = 1/sqrt(ivar), same scaling.
    ivar<=0 or non-finite omits the band (never an upper limit, never a
    BL/AllWISE fallback); negative flux with ivar>0 is kept.
    """
    out: list[BandMeasurement] = []
    for idx, flux, ivar, name in (
        (0, w1_flux, w1_ivar, "wise_w1"),
        (1, w2_flux, w2_ivar, "wise_w2"),
    ):
        flux_s = _require_scalar(flux, name)
        ivar_s = _require_scalar(ivar, f"{name}_ivar")
        if not np.isfinite(flux_s) or not np.isfinite(ivar_s) or ivar_s <= 0:
            continue
        scale = unwise_raw_scale_jy(idx) * 10.0 ** (0.4 * LS_DR9_W12_VEGA_TO_AB[idx])
        row = _gaussian(
            name,
            flux_s * scale,
            (1.0 / np.sqrt(ivar_s)) * scale,
            cal_version=CAL_VERSION_LS_DR9_W12,
            source="ls_dr9_tractor",
            cal_frac=WISE_CAL_FRAC[idx],
        )
        if row is not None:
            out.append(row)
    return tuple(out)


def desi_bl_vega_to_jy(mag, mag_err, *, band_idx: int):
    """DESI BL W1/W2 Vega mag/error → Jy. Independent of unWISE raw units."""
    if band_idx not in (0, 1):
        raise ContractError("DESI BL Vega mag helper is W1/W2 only")
    mag_a, err_a = _broadcast_phot(mag, mag_err)
    fnu = np.power(10.0, -0.4 * mag_a) * float(WISE_FLAT_FNU_JY[band_idx])
    sigma = np.abs(fnu) * err_a * np.log(10.0) / 2.5
    ok = (
        np.isfinite(mag_a)
        & (mag_a > 0)
        & np.isfinite(err_a)
        & (err_a > 0)
        & np.isfinite(fnu)
        & np.isfinite(sigma)
        & (sigma > 0)
    )
    sigma = np.where(ok, sigma, np.nan)
    return fnu, sigma, ok


def desi_bl_w12_bands(*, w1, w1_err, w2, w2_err) -> tuple[BandMeasurement, ...]:
    """DESI BL catalog Vega magnitudes. Do not pass unWISE raw flux here."""
    out: list[BandMeasurement] = []
    for idx, mag, err, name in (
        (0, w1, w1_err, "wise_w1"),
        (1, w2, w2_err, "wise_w2"),
    ):
        mag_s = _require_scalar(mag, name)
        err_s = _require_scalar(err, f"{name}_err")
        fnu, sigma, ok = desi_bl_vega_to_jy(mag_s, err_s, band_idx=idx)
        if not bool(ok):
            continue
        row = _gaussian(
            name,
            fnu,
            sigma,
            cal_version=CAL_VERSION_DESI_BL_W12,
            source="desi_bl_vega",
            cal_frac=WISE_CAL_FRAC[idx],
        )
        if row is not None:
            out.append(row)
    return tuple(out)


def allwise_w34_bands(
    *,
    w3flux,
    w3sigflux,
    w4flux,
    w4sigflux,
    ph_qual: str,
    cc_flags: str,
) -> tuple[BandMeasurement, ...]:
    out: list[BandMeasurement] = []
    qph = str(ph_qual or "")
    flags = str(cc_flags or "")
    for idx, flux, sigma, name in (
        (2, w3flux, w3sigflux, "wise_w3"),
        (3, w4flux, w4sigflux, "wise_w4"),
    ):
        flux_s = _require_scalar(flux, name)
        sig_s = _require_scalar(sigma, f"{name}_sigma")
        if not allwise_band_usable(
            flux=flux_s,
            sigma=sig_s,
            ph_qual=qph,
            cc_flags=flags,
            band_idx=idx,
        ):
            continue
        scale = allwise_dn_scale_jy(idx)
        row = _gaussian(
            name,
            flux_s * scale,
            sig_s * scale,
            cal_version=CAL_VERSION_ALLWISE,
            source="allwise_dn",
            cal_frac=WISE_CAL_FRAC[idx],
            ph_qual=qph[idx],
            cc_flag=flags[idx],
        )
        if row is not None:
            out.append(row)
    return tuple(out)


def ls_dr9_w34_bands(
    *, w3_flux, w3_ivar, w4_flux, w4_ivar
) -> tuple[BandMeasurement, ...]:
    """LS DR9 tractor forced photometry, AB nmgy. No Galactic extinction.

    ivar<=0 or non-finite makes the band unavailable (omitted, not a limit).
    Negative flux with ivar>0 is a valid weak measurement and is kept.
    """
    out: list[BandMeasurement] = []
    for idx, flux, ivar, name in (
        (2, w3_flux, w3_ivar, "wise_w3"),
        (3, w4_flux, w4_ivar, "wise_w4"),
    ):
        flux_s = _require_scalar(flux, name)
        ivar_s = _require_scalar(ivar, f"{name}_ivar")
        if not np.isfinite(flux_s) or not np.isfinite(ivar_s) or ivar_s <= 0:
            continue
        row = _gaussian(
            name,
            flux_s * NMGY_TO_JY_AB,
            (1.0 / np.sqrt(ivar_s)) * NMGY_TO_JY_AB,
            cal_version=CAL_VERSION_LS_DR9_W34,
            source="ls_dr9_tractor",
            cal_frac=WISE_CAL_FRAC[idx],
        )
        if row is not None:
            out.append(row)
    return tuple(out)


def assemble_source_photometry(
    source_id: SourceId | str,
    *,
    z: float,
    optical: tuple[BandMeasurement, ...] = (),
    w12: tuple[BandMeasurement, ...] = (),
    w34: tuple[BandMeasurement, ...] = (),
    w34_source: str = "allwise_dn",
) -> SourcePhotometry:
    """No-NIR assemble: optical + W1/W2 (unWISE raw or DESI BL Vega) + W3/W4.

    Missing bands are omitted. NIR (JHK/Y) is refused. W1/W2 are not AllWISE.
    W3/W4 come from exactly one source: ``allwise_dn`` (default contract) or
    ``ls_dr9_tractor`` (LS DR9 tractor forced photometry). Never mixed.
    """
    sid = str(as_source_id(source_id))
    if w34_source not in W34_SOURCES:
        raise ContractError(f"unknown W3/W4 source contract {w34_source!r}")
    opt_names = {b.band for b in optical}
    if opt_names - ALLOWED_OPTICAL_BANDS:
        bad = sorted(opt_names - ALLOWED_OPTICAL_BANDS)[0]
        raise ContractError(f"optical band {bad!r} not allowed in no-NIR set")
    w12_names = {b.band for b in w12}
    if w12_names - ALLOWED_W12_BANDS:
        raise ContractError("w12 must be wise_w1/wise_w2")
    bad_src = {b.source for b in w12} - W12_SOURCES
    if bad_src:
        raise ContractError(
            f"W1/W2 source {sorted(bad_src)[0]!r} is not unWISE catalog, LS DR9 tractor or DESI BL Vega"
        )
    w34_names = {b.band for b in w34}
    if w34_names - ALLOWED_W34_BANDS:
        raise ContractError("w34 must be wise_w3/wise_w4")
    if {b.source for b in w34} - {w34_source}:
        raise ContractError(f"W3/W4 source must be {w34_source}")
    bands = tuple(optical) + tuple(w12) + tuple(w34)
    return SourcePhotometry(source_id=sid, z=float(z), bands=bands)
