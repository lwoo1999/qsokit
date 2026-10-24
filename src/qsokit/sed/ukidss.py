"""UKIDSS LAS YJHK on the linear-Jy calibration layer (S10 paired diagnostic).

Extension module only: the production no-NIR contract files
(``sed/linear.py``, ``sed/linear_fit.py``, ``sed/photon.py``,
``constants.py``) keep their default behavior byte-identical, so the
``optwise_lsw3c_w4prov_v20260924`` model contract still reproduces.

The paired fitter delegates to ``linear_fit.fit_source`` with an extended
band→kernel registry, so the y-axis fit inherits the current production
contract exactly: same hc model, bounds, starts, error policy, W3/W4
censored likelihood, SourceModelCache fast path, and acceptance rules.
UKIDSS rows are always Gaussian with cal_frac=None: chi2 sigma = sigma_stat
(LAS catalog errors), no invented calibration floor.

Vega→Jy zero points and Cardelli+1989 R_V=3.1 A/E(B-V) (Y interpolated)
match ``sed/filters.py`` / ``sed/prepare.py``. The 2MASS fallback of the old
control path is not used here. Statistical sigma and cal_frac stay separate;
signed flux stays Gaussian (no log/clip/upper-limit).
"""

from __future__ import annotations

from dataclasses import dataclass
from importlib.resources import as_file, files
from pathlib import Path

import numpy as np

from qsokit.errors import ContractError
from qsokit.hashing import file_sha256
from qsokit.ids import as_source_id
from qsokit.sed.linear import (
    ALLOWED_NONIR_BANDS,
    BandMeasurement,
    SourcePhotometry,
)
from qsokit.sed.photon import PhotonKernel, _load_xy

UKIDSS_BANDS = ("ukidss_y", "ukidss_j", "ukidss_h", "ukidss_k")
# LAS Vega zero points (Jy), same values as sed/filters.py ukidss_zp_jy.
UKIDSS_ZP_JY = {
    "ukidss_y": 2026.0,
    "ukidss_j": 1530.0,
    "ukidss_h": 1019.0,
    "ukidss_k": 631.0,
}
# Cardelli+1989 R_V=3.1 A/E(B-V), Y interpolated; same as sed/prepare.py.
UKIDSS_A_OVER_EBV = {
    "ukidss_y": 1.13,
    "ukidss_j": 0.87,
    "ukidss_h": 0.54,
    "ukidss_k": 0.35,
}
CAL_VERSION_UKIDSS = "ukidss_las_v20260917"
UKIDSS_SOURCE = "ukidss_las"
ALLOWED_BANDS_WITH_UKIDSS = ALLOWED_NONIR_BANDS | frozenset(UKIDSS_BANDS)
_UKIDSS_RSR = ("Y", "J", "H", "K")


def _ukidss_rsr(rel: str):
    return files("qsokit.assets").joinpath("survey_rsr", "ukidss", rel)


def ukidss_vega_mag_to_jy(mag, err, *, band: str):
    """UKIDSS LAS Vega mag/err → Jy. Same form as desi_bl_vega_to_jy.

    Invalid inputs (non-finite, mag<=0 sentinel, err<=0) are rejected
    *before* the exponential so a sentinel like -99 cannot overflow.
    ``ukidss_yjhk_bands`` gives these rows cal_frac=None, i.e. the declared
    error policy is chi2 sigma = sigma_stat (LAS catalog errors only, per
    ``sigma_for_chi2``); no calibration floor is invented for UKIDSS.
    """
    if band not in UKIDSS_ZP_JY:
        raise ContractError(f"unknown UKIDSS band {band!r}")
    try:
        mag_a = float(mag)
        err_a = float(err)
    except (TypeError, ValueError):
        return 0.0, 0.0, False
    if not (np.isfinite(mag_a) and mag_a > 0 and np.isfinite(err_a) and err_a > 0):
        return 0.0, 0.0, False
    fnu = 10.0 ** (-0.4 * mag_a) * UKIDSS_ZP_JY[band]
    sigma = abs(fnu) * err_a * np.log(10.0) / 2.5
    ok = np.isfinite(fnu) and np.isfinite(sigma) and sigma > 0
    if not ok:
        return 0.0, 0.0, False
    return fnu, sigma, ok


def ukidss_yjhk_bands(
    *,
    ymag: float,
    e_ymag: float,
    jmag: float,
    e_jmag: float,
    hmag: float,
    e_hmag: float,
    kmag: float,
    e_kmag: float,
    ebv: float,
) -> tuple[BandMeasurement, ...]:
    """LAS YJHK rows → BandMeasurements, dereddened by the same SFD EBV used
    for the DESI optical bands. Invalid bands are omitted, never limited."""
    ebv_s = float(ebv)
    if not np.isfinite(ebv_s) or ebv_s < 0:
        raise ContractError(f"ebv must be finite >= 0, got {ebv}")
    out: list[BandMeasurement] = []
    for band, mag, err in (
        ("ukidss_y", ymag, e_ymag),
        ("ukidss_j", jmag, e_jmag),
        ("ukidss_h", hmag, e_hmag),
        ("ukidss_k", kmag, e_kmag),
    ):
        fnu, sigma, ok = ukidss_vega_mag_to_jy(mag, err, band=band)
        if not ok:
            continue
        scale = 10.0 ** (0.4 * UKIDSS_A_OVER_EBV[band] * ebv_s)
        out.append(
            BandMeasurement(
                band=band,
                fnu_jy=float(fnu * scale),
                sigma_stat_jy=float(sigma * scale),
                cal_version=CAL_VERSION_UKIDSS,
                source=UKIDSS_SOURCE,
                cal_frac=None,
            )
        )
    return tuple(out)


def ukidss_kernel_map() -> dict[str, PhotonKernel]:
    """Photon kernels from packaged survey_rsr/ukidss/{Y,J,H,K} (nm, descending)."""
    out: dict[str, PhotonKernel] = {}
    for band, rel in zip(UKIDSS_BANDS, _UKIDSS_RSR, strict=True):
        lam_nm, resp = _load_xy(_ukidss_rsr(rel), wave_scale=1.0, response_col=1)
        order = np.argsort(lam_nm)
        out[band] = PhotonKernel(
            band,
            lam_nm[order] / 1e3,
            resp[order],
            UKIDSS_ZP_JY[band],
        )
    return out


@dataclass(frozen=True, slots=True)
class PilotPhotometry(SourcePhotometry):
    """SourcePhotometry subclass that also allows the four UKIDSS bands.

    Being a ``SourcePhotometry`` instance lets the paired records go through
    the production ``linear_fit.fit_source`` unchanged; only the band
    whitelist and the kernel registry are wider.
    """

    def __post_init__(self) -> None:
        as_source_id(self.source_id)
        if not np.isfinite(self.z) or self.z <= 0:
            raise ContractError("z must be finite and > 0")
        names = [b.band for b in self.bands]
        if len(names) != len(set(names)):
            raise ContractError(f"duplicate band in {self.source_id}")
        unknown = [n for n in names if n not in ALLOWED_BANDS_WITH_UKIDSS]
        if unknown:
            raise ContractError(f"band {unknown[0]!r} not allowed in pilot set")


# --- paired fitter ------------------------------------------------------------

from qsokit.sed import linear_fit as lf  # noqa: E402

_KERNELS_ALL: dict | None = None


def build_ukidss_model_contract(*, include_cal: bool) -> dict:
    """Production sed_model_v1 contract plus the UKIDSS extension.

    Hashes the four UKIDSS RSR files and pins zp / A/E(B-V) so chunked
    resume refuses a stale chunk written under a different extension.
    ``sed_model_ukidss_v2`` delegates to the current production fitter
    (censored W3/W4 likelihood + SourceModelCache); the v20260917
    ``sed_model_ukidss_v1`` was a Gaussian-only pilot under the old
    AllWISE-W3/W4 contract and must not be resumed into this chain.
    """
    from qsokit.sed.resume_hash import build_sed_model_contract

    contract = build_sed_model_contract(include_cal=include_cal)
    contract["kind"] = "sed_model_ukidss_v2"
    contract["ukidss_bands"] = list(UKIDSS_BANDS)
    contract["ukidss_zp_jy"] = {b: UKIDSS_ZP_JY[b] for b in UKIDSS_BANDS}
    contract["ukidss_a_over_ebv"] = {b: UKIDSS_A_OVER_EBV[b] for b in UKIDSS_BANDS}
    contract["ukidss_cal_frac"] = None  # chi2 sigma = sigma_stat, no floor
    hashed = {}
    for band, rel in zip(UKIDSS_BANDS, _UKIDSS_RSR, strict=True):
        with as_file(_ukidss_rsr(rel)) as path:
            hashed[band] = file_sha256(Path(path))
    contract["ukidss_rsr_sha256"] = hashed
    return contract


def _kernels_all() -> dict[str, PhotonKernel]:
    global _KERNELS_ALL
    if _KERNELS_ALL is None:
        _KERNELS_ALL = {**lf._kernels(), **ukidss_kernel_map()}
    return _KERNELS_ALL


def fit_source_ukidss(
    phot: PilotPhotometry, *, include_cal: bool = True, cosmo
) -> lf.LinearFitResult:
    """Production ``linear_fit.fit_source`` with the extended UKIDSS kernel map.

    Identical model, bounds, starts, error policy, censored-band likelihood,
    model cache, and acceptance rules; only the band→kernel registry grows
    by the four UKIDSS kernels. UKIDSS rows are Gaussian with cal_frac=None,
    so ``fit_source`` treats their chi2 sigma as sigma_stat.
    """
    if not isinstance(phot, PilotPhotometry):
        raise ContractError("fit_source_ukidss requires PilotPhotometry")
    return lf.fit_source(
        phot, include_cal=include_cal, kernel_map=_kernels_all(), cosmo=cosmo
    )
