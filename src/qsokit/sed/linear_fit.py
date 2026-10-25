"""Linear-Jy Gaussian SED fit on SourcePhotometry. Same hc physical model.

Does not write FitTable or apply Av/CF/chi² sample gates. Failed fits return
an explicit status and NaN derived values, never fabricated numbers.
Diagnostics (sparse IR, temperature bounds, Jacobian rank) are recorded only.
They do not prove CF identifiability.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.optimize as opt

from qsokit.cf import log_cf
from qsokit.constants import (
    C_CM_S,
    CM_PER_MPC,
    DISK_AMP_TO_L5100,
    smc_av_to_physical,
)
from qsokit.errors import ContractError
from qsokit.ids import as_source_id
from qsokit.sed.censoring import neg2loglike_censored
from qsokit.sed.hc import BOUNDS, INITIAL_PARAMS, get_sed, integrate_dust_luminosity
from qsokit.sed.linear import (
    CENSORED_KINDS,
    CHI2_ERROR_POLICY,
    SourcePhotometry,
    sigma_for_chi2,
)
from qsokit.sed.models import blackbody, disk_powlaw, dust_models, ec
from qsokit.sed.photon import (
    PhotonKernel,
    _trapz,
    fnu_jy_from_lambda_l_lambda,
    nonir_kernel_map,
)

N_PARAM = 5
MIN_NBAND = 5
_LB = np.asarray(BOUNDS.lb, dtype=float)
_UB = np.asarray(BOUNDS.ub, dtype=float)
TEMP_LO = float(_LB[1])
TEMP_HI = float(_UB[1])
TEMP_STARTS = (1000.0, 1500.0)
TEMP_BOUND_ATOL = 1.0
IR_BANDS = frozenset({"wise_w1", "wise_w2", "wise_w3", "wise_w4"})
STATUS_OK = "ok"
STATUS_INSUFFICIENT_BANDS = "insufficient_bands"
STATUS_NO_OPTICAL = "no_optical"
STATUS_NO_IR = "no_ir"
STATUS_OPTIMIZER_FAILED = "optimizer_failed"
STATUS_W34_MISSING = "w34_missing"
W34_BANDS = ("wise_w3", "wise_w4")
FIT_ERROR_POLICY = (
    CHI2_ERROR_POLICY
    + " Default include_cal=True uses hypot(sigma_stat, cal_frac*|fnu_jy|); "
    "chi2_stat is sigma_stat only at the same best-fit parameters. "
    "Signed flux enters the Gaussian residual; no log, clip, or UL. "
    "ok requires optimizer success, finite params/prediction/derived, and "
    "Ldust>0. ndof/jac diagnostics and temperature bounds are not gates. "
    "Censored W3/W4 bands (upper_limit, blend_upper) enter only through "
    "-2 log Phi (sed.censoring); chi2 sums Gaussian bands only and the "
    "censored terms are reported separately as cens_deviance."
)
PARAM_NAMES = ("disk_amp", "dust_temp", "dust_lbol", "av_smc", "cold_dust")
HOT_DUST_COLS = (1, 2)  # dust_temp, dust_lbol; CF amplitude is dust_lbol
NO_COLD_COLS = (0, 1, 2, 3)
COLD_DUST_COL = 4
_X_SCALE = np.array([1.0, 500.0, 1.0, 0.2, 1.0], dtype=float)
_KERNELS: dict[str, PhotonKernel] | None = None


def _kernels() -> dict[str, PhotonKernel]:
    global _KERNELS
    if _KERNELS is None:
        _KERNELS = nonir_kernel_map()
    return _KERNELS


def _unpack(params) -> np.ndarray:
    p = np.asarray(params, dtype=float)
    if p.shape != (N_PARAM,):
        raise ContractError(f"SED params must have length {N_PARAM}")
    return p


def model_fnu_jy(
    params, z: float, kernels: tuple[PhotonKernel, ...], dust_model, *, cosmo
):
    """Photon-mean Fν (Jy) for each kernel. S is hc λL_λ."""
    p = _unpack(params)
    sed = get_sed(dust_model, p)
    out = np.empty(len(kernels), dtype=float)
    for i, kernel in enumerate(kernels):
        lam_obs = kernel.wavelength_um
        s = np.asarray(sed(lam_obs / (1.0 + z)), dtype=float)
        fnu = fnu_jy_from_lambda_l_lambda(s, z, lam_obs, cosmo=cosmo)
        out[i] = kernel.mean_fnu(lam_obs, fnu)
    return out


class SourceModelCache:
    """Parameter-independent pieces of ``model_fnu_jy`` for one (z, kernels).

    Same arrays and the same floating-point operation order as
    ``model_fnu_jy``/``get_sed``/``fnu_jy_from_lambda_l_lambda``/
    ``PhotonKernel.mean_fnu``, so predictions are bitwise identical:
    D_L(z), rest wavelengths, the scalar disk template (``disk_powlaw`` at
    amp=1, then ``amp *``), SMC ``ec``, CLUMPY templates and the kernel
    normalisation are computed once instead of per residual call. The
    identity ``np.interp`` onto the kernel grid is skipped (exact on grid).
    A template that raises keeps raising on every call, as before.

    The element-wise part runs once on all kernel grids laid end to end; the
    trapezoid sum stays per kernel (``scipy.integrate.trapezoid``'s formula on
    a contiguous slice), so the summation order is unchanged.
    """

    def __init__(self, z: float, kernels: tuple[PhotonKernel, ...], *, cosmo):
        if z <= 0 or not np.isfinite(z):
            raise ContractError("z must be finite and > 0")
        dl_cm = float(cosmo.luminosity_distance(z).value) * CM_PER_MPC
        self.fnu_den = 4.0 * np.pi * dl_cm**2 * C_CM_S
        self.kernels = kernels
        self.x = [k.wavelength_um / (1.0 + z) for k in kernels]
        self.lam_cm = [k.wavelength_um * 1e-4 for k in kernels]
        self.kern_den = [
            _trapz(k.response / k.wavelength_um, k.wavelength_um) for k in kernels
        ]
        self.disk = [np.asarray(disk_powlaw(x, 1.0), dtype=float) for x in self.x]
        self.ec = [ec(x) for x in self.x]
        self._dust: dict[int, list | BaseException] = {}
        self._dust_flat: dict[int, np.ndarray] = {}
        ends = np.cumsum([k.wavelength_um.size for k in kernels])
        self._slices = [
            slice(int(e - k.wavelength_um.size), int(e))
            for e, k in zip(ends, kernels, strict=True)
        ]
        self._x_flat = _concat(self.x)
        self._disk_flat = _concat(self.disk)
        self._ec_flat = _concat(self.ec)
        self._lam_cm_flat = _concat(self.lam_cm)
        self._resp_flat = _concat([k.response for k in kernels])
        self._lam_flat = _concat([k.wavelength_um for k in kernels])
        self._dlam = [k.wavelength_um[1:] - k.wavelength_um[:-1] for k in kernels]

    def dust(self, dust_model) -> list:
        key = id(dust_model)
        if key not in self._dust:
            try:
                self._dust[key] = [dust_model(x) for x in self.x]
            except Exception as exc:
                self._dust[key] = exc
        got = self._dust[key]
        if isinstance(got, BaseException):
            raise got
        return got

    def _dust_concat(self, dust_model) -> np.ndarray:
        key = id(dust_model)
        flat = self._dust_flat.get(key)
        if flat is None:
            flat = self._dust_flat[key] = _concat(self.dust(dust_model))
        return flat

    def model_fnu_jy(self, params, dust_model) -> np.ndarray:
        disk_amp, dust_temp, dust_lbol, av, cold_dust = _unpack(params)
        disk_amp = 10**disk_amp
        dust_lbol = 10**dust_lbol
        cold_dust = 10**cold_dust
        dust = self._dust_concat(dust_model)
        bb = blackbody(self._x_flat, dust_temp, dust_lbol)
        pl = disk_amp * self._disk_flat
        cd = cold_dust * dust
        ext = np.exp(self._ec_flat * av)
        s = np.asarray((bb + pl + cd) * ext, dtype=float)
        fnu = s * self._lam_cm_flat / self.fnu_den / 1e-23
        if not np.isfinite(fnu).all():
            raise ContractError("mean_fnu inputs must be finite")
        y = fnu * self._resp_flat / self._lam_flat
        out = np.empty(len(self.kernels), dtype=float)
        for i, sl in enumerate(self._slices):
            yi = y[sl]
            integral = float(
                np.sum(self._dlam[i] * (yi[1:] + yi[:-1]) / 2.0, dtype=np.float64)
            )
            out[i] = integral / self.kern_den[i]
        return out


def _concat(arrays) -> np.ndarray:
    return np.concatenate([np.asarray(a, dtype=float) for a in arrays])


def derived_from_params(params, dust_model) -> dict:
    """Av/L5100/Ldust(1–3 μm)/CF from one parameter vector. No extra fit."""
    p = _unpack(params)
    log_l5100 = float(p[0] + DISK_AMP_TO_L5100)
    l_dust = float(integrate_dust_luminosity(dust_model, p))
    cf = float(log_cf(l_dust, log_l5100))
    av_smc = float(p[3])
    return {
        "disk_amp": float(p[0]),
        "dust_temp": float(p[1]),
        "dust_lbol": float(p[2]),
        "av_smc": av_smc,
        "av_physical": float(smc_av_to_physical(av_smc)),
        "cold_dust": float(p[4]),
        "log_l5100": log_l5100,
        "l_dust_1to3": l_dust,
        "log_cf": cf,
    }


def trial_is_acceptable(opt_res, pred, derived) -> bool:
    """Converged optimizer, finite vectors, and Ldust>0. max_nfev is not ok."""
    if not bool(getattr(opt_res, "success", False)):
        return False
    x = np.asarray(getattr(opt_res, "x", []), dtype=float)
    if x.shape != (N_PARAM,) or not np.isfinite(x).all():
        return False
    pred_a = np.asarray(pred, dtype=float)
    if pred_a.size == 0 or not np.isfinite(pred_a).all():
        return False
    if not derived:
        return False
    for key in (
        "disk_amp",
        "dust_temp",
        "dust_lbol",
        "av_smc",
        "av_physical",
        "cold_dust",
        "log_l5100",
        "l_dust_1to3",
        "log_cf",
    ):
        val = derived.get(key, np.nan)
        if not np.isfinite(val):
            return False
    return float(derived["l_dust_1to3"]) > 0.0


def _scaled_svd_rank_cond(scaled) -> tuple[int, float]:
    if scaled.size == 0 or not np.isfinite(scaled).all():
        return 0, float("nan")
    singular = np.linalg.svd(scaled, compute_uv=False)
    if singular.size == 0 or not np.isfinite(singular).all():
        return 0, float("nan")
    peak = float(singular[0])
    if peak <= 0:
        return 0, float("nan")
    tol = max(scaled.shape) * np.finfo(float).eps * peak
    rank = int(np.sum(singular > tol))
    floor = float(singular[-1])
    if floor <= 0:
        return rank, float("inf")
    return rank, float(peak / floor)


def jac_diagnostics(jac, x_scale=_X_SCALE) -> tuple[int, float]:
    """Rank and condition of Jacobian columns scaled by x_scale."""
    arr = np.asarray(jac, dtype=float)
    scale = np.asarray(x_scale, dtype=float)
    if arr.ndim != 2 or arr.shape[1] != N_PARAM or scale.shape != (N_PARAM,):
        return 0, float("nan")
    if not np.isfinite(arr).all() or not np.isfinite(scale).all():
        return 0, float("nan")
    return _scaled_svd_rank_cond(arr * scale)


def jac_subspace_diagnostics(jac, columns, x_scale=_X_SCALE) -> tuple[int, float]:
    """Rank and condition of selected Jacobian columns. Same SVD rule."""
    arr = np.asarray(jac, dtype=float)
    scale = np.asarray(x_scale, dtype=float)
    cols = np.asarray(columns, dtype=int)
    if arr.ndim != 2 or arr.shape[1] != N_PARAM or scale.shape != (N_PARAM,):
        return 0, float("nan")
    if cols.size == 0 or np.any(cols < 0) or np.any(cols >= N_PARAM):
        raise ContractError(f"Jacobian subspace columns invalid: {columns!r}")
    if not np.isfinite(arr).all() or not np.isfinite(scale).all():
        return 0, float("nan")
    return _scaled_svd_rank_cond(arr[:, cols] * scale[cols])


def residual_jacobian(
    phot: SourcePhotometry,
    params,
    dust_model,
    *,
    include_cal: bool = True,
    cosmo,
):
    """Gaussian-residual Jacobian at stored parameters. Not a refit."""
    p = _unpack(params)
    kernels = tuple(_kernels()[b.band] for b in phot.bands)
    obs = np.array([b.fnu_jy for b in phot.bands], dtype=float)
    sigma = np.array(
        [sigma_for_chi2(b, include_cal=include_cal) for b in phot.bands],
        dtype=float,
    )

    def residual(x):
        pred = model_fnu_jy(x, phot.z, kernels, dust_model, cosmo=cosmo)
        if not np.isfinite(pred).all():
            return np.full(obs.shape, 1.0e6)
        return (obs - pred) / sigma

    r0 = residual(p)
    jac = np.empty((r0.size, N_PARAM), dtype=float)
    sqrt_eps = float(np.sqrt(np.finfo(float).eps))
    for j in range(N_PARAM):
        step = sqrt_eps * max(abs(float(p[j])), float(_X_SCALE[j]))
        if step <= 0:
            step = sqrt_eps
        if float(p[j]) + step > float(_UB[j]) and float(p[j]) - step >= float(_LB[j]):
            step = -step
        pp = p.copy()
        pp[j] = p[j] + step
        jac[:, j] = (residual(pp) - r0) / step
    return jac


def classify_hot_dust_jac(jac, x_scale=_X_SCALE) -> dict:
    """Label hot-dust vs cold-dust Jacobian degeneracy. Not a membership gate.

    ``jac_rank < 5`` mixes cold-dust degeneracy. Hot-dust/CF uses columns
    ``dust_temp`` and ``dust_lbol`` only.
    """
    full_rank, full_cond = jac_diagnostics(jac, x_scale=x_scale)
    no_cold_rank, no_cold_cond = jac_subspace_diagnostics(
        jac, NO_COLD_COLS, x_scale=x_scale
    )
    hot_rank, hot_cond = jac_subspace_diagnostics(jac, HOT_DUST_COLS, x_scale=x_scale)
    return {
        "full_rank": int(full_rank),
        "full_condition": float(full_cond),
        "no_cold_rank": int(no_cold_rank),
        "no_cold_condition": float(no_cold_cond),
        "hot_dust_rank": int(hot_rank),
        "hot_dust_condition": float(hot_cond),
        "cold_dust_only_degenerate": bool(
            full_rank < N_PARAM and no_cold_rank == len(NO_COLD_COLS)
        ),
        "hot_dust_unmeasurable": bool(hot_rank < len(HOT_DUST_COLS)),
        "not_a_membership_gate": True,
        "not_all_rank_lt_5": True,
    }


@dataclass(frozen=True, slots=True)
class LinearFitResult:
    source_id: str
    z: float
    status: str
    success: bool
    nband: int
    n_optical: int
    n_ir: int
    ndof: int
    include_cal: bool
    error_policy: str
    chi2: float
    chi2_stat: float
    dust_model: int
    optimizer_status: int
    temp_at_lo_bound: bool
    temp_at_hi_bound: bool
    jac_rank: int
    jac_condition: float
    n_trial_error: int
    n_trial_accepted: int
    disk_amp: float
    dust_temp: float
    dust_lbol: float
    av_smc: float
    av_physical: float
    cold_dust: float
    log_l5100: float
    l_dust_1to3: float
    log_cf: float
    n_censored: int = 0
    cens_deviance: float = 0.0
    n_limit_exceeded: int = 0

    def __post_init__(self) -> None:
        as_source_id(self.source_id)


def _nan_derived() -> dict:
    return {
        "disk_amp": float("nan"),
        "dust_temp": float("nan"),
        "dust_lbol": float("nan"),
        "av_smc": float("nan"),
        "av_physical": float("nan"),
        "cold_dust": float("nan"),
        "log_l5100": float("nan"),
        "l_dust_1to3": float("nan"),
        "log_cf": float("nan"),
    }


def _result(phot: SourcePhotometry, *, status: str, include_cal: bool, **extra):
    n_optical = sum(1 for b in phot.bands if b.band not in IR_BANDS)
    n_ir = sum(1 for b in phot.bands if b.band in IR_BANDS)
    nband = len(phot.bands)
    derived = extra.pop("derived", _nan_derived())
    return LinearFitResult(
        source_id=phot.source_id,
        z=phot.z,
        status=status,
        success=status == STATUS_OK,
        nband=nband,
        n_optical=n_optical,
        n_ir=n_ir,
        ndof=int(nband - N_PARAM),
        include_cal=bool(include_cal),
        error_policy=FIT_ERROR_POLICY,
        chi2=float(extra.pop("chi2", np.nan)),
        chi2_stat=float(extra.pop("chi2_stat", np.nan)),
        dust_model=int(extra.pop("dust_model", -1)),
        optimizer_status=int(extra.pop("optimizer_status", -1)),
        temp_at_lo_bound=bool(extra.pop("temp_at_lo_bound", False)),
        temp_at_hi_bound=bool(extra.pop("temp_at_hi_bound", False)),
        jac_rank=int(extra.pop("jac_rank", -1)),
        jac_condition=float(extra.pop("jac_condition", np.nan)),
        n_trial_error=int(extra.pop("n_trial_error", 0)),
        n_trial_accepted=int(extra.pop("n_trial_accepted", 0)),
        n_censored=sum(1 for b in phot.bands if b.kind in CENSORED_KINDS),
        cens_deviance=float(extra.pop("cens_deviance", 0.0)),
        n_limit_exceeded=int(extra.pop("n_limit_exceeded", 0)),
        **derived,
    )


def _chi2(obs, pred, sigma) -> float:
    r = (obs - pred) / sigma
    if not np.isfinite(r).all():
        return float("nan")
    return float(np.dot(r, r))


def _starts() -> list[np.ndarray]:
    out = []
    base = np.asarray(INITIAL_PARAMS, dtype=float)
    for temp in TEMP_STARTS:
        p = base.copy()
        p[1] = float(temp)
        out.append(p)
    return out


def _run_least_squares(residual, x0):
    return opt.least_squares(
        residual,
        x0,
        bounds=(_LB, _UB),
        x_scale=_X_SCALE,
    )


def fit_source(
    phot: SourcePhotometry,
    *,
    include_cal: bool = True,
    kernel_map: dict | None = None,
    cosmo,
) -> LinearFitResult:
    """Fit one source. Default χ² includes cal_frac; chi2_stat is always stored.

    ``kernel_map=None`` keeps the production no-NIR kernel registry; an
    extended registry (e.g. the UKIDSS paired diagnostic) is injected by the
    caller without changing the model, starts, bounds, or acceptance rules.
    """
    if not isinstance(phot, SourcePhotometry):
        raise ContractError("fit_source requires SourcePhotometry")
    n_optical = sum(1 for b in phot.bands if b.band not in IR_BANDS)
    n_ir = sum(1 for b in phot.bands if b.band in IR_BANDS)
    if n_optical == 0:
        return _result(phot, status=STATUS_NO_OPTICAL, include_cal=include_cal)
    if n_ir == 0:
        return _result(phot, status=STATUS_NO_IR, include_cal=include_cal)
    if len(phot.bands) < MIN_NBAND:
        return _result(phot, status=STATUS_INSUFFICIENT_BANDS, include_cal=include_cal)

    kern_map = _kernels() if kernel_map is None else kernel_map
    kernels = tuple(kern_map[b.band] for b in phot.bands)
    cache = SourceModelCache(phot.z, kernels, cosmo=cosmo)
    cens = np.array([b.kind in CENSORED_KINDS for b in phot.bands], dtype=bool)
    gauss = ~cens
    obs = np.array([b.fnu_jy for b in phot.bands], dtype=float)
    sig_cal = np.array(
        [sigma_for_chi2(b, include_cal=True) for b in phot.bands], dtype=float
    )
    sig_stat = np.array(
        [sigma_for_chi2(b, include_cal=False) for b in phot.bands], dtype=float
    )
    sigma = sig_cal if include_cal else sig_stat
    cens_bands = [b for b in phot.bands if b.kind in CENSORED_KINDS]

    def cens_terms(pred):
        return np.array(
            [
                neg2loglike_censored(
                    pred_j,
                    kind=b.kind,
                    fnu=b.fnu_jy,
                    sigma_stat=b.sigma_stat_jy,
                    cal_frac=b.cal_frac if include_cal else None,
                    nsigma=b.limit_nsigma,
                )
                for pred_j, b in zip(pred[cens], cens_bands, strict=True)
            ],
            dtype=float,
        )

    best_chi2 = np.inf
    best = None
    n_trial_error = 0
    n_trial_accepted = 0
    for model_index, dust_model in enumerate(dust_models):

        def residual(params, dm=dust_model):
            pred = cache.model_fnu_jy(params, dm)
            if not np.isfinite(pred).all():
                return np.full(obs.shape, 1.0e6)
            if not cens.any():
                return (obs - pred) / sigma
            out = np.empty(obs.shape)
            out[gauss] = (obs[gauss] - pred[gauss]) / sigma[gauss]
            out[cens] = np.sqrt(np.clip(cens_terms(pred), 0.0, None))
            return out

        for x0 in _starts():
            try:
                opt_res = _run_least_squares(residual, x0)
                pred = cache.model_fnu_jy(opt_res.x, dust_model)
                derived = derived_from_params(opt_res.x, dust_model)
            except Exception:
                n_trial_error += 1
                continue
            if not trial_is_acceptable(opt_res, pred, derived):
                continue
            chi2 = _chi2(obs[gauss], pred[gauss], sigma[gauss])
            dev = float(cens_terms(pred).sum()) if cens.any() else 0.0
            if not np.isfinite(chi2) or not np.isfinite(dev):
                continue
            n_trial_accepted += 1
            if chi2 + dev < best_chi2:
                best_chi2 = chi2 + dev
                best = (opt_res, model_index, dust_model, pred, derived, chi2, dev)

    if best is None:
        return _result(
            phot,
            status=STATUS_OPTIMIZER_FAILED,
            include_cal=include_cal,
            n_trial_error=n_trial_error,
            n_trial_accepted=0,
        )

    opt_res, model_index, dust_model, pred, derived, best_chi2, best_dev = best
    chi2_stat = _chi2(obs[gauss], pred[gauss], sig_stat[gauss])
    n_exceed = sum(
        1
        for pred_j, b in zip(pred[cens], cens_bands, strict=True)
        if pred_j
        > (b.limit_nsigma * b.sigma_stat_jy if b.kind == "upper_limit" else b.fnu_jy)
    )
    temp = float(opt_res.x[1])
    rank, cond = jac_diagnostics(getattr(opt_res, "jac", None))
    return _result(
        phot,
        status=STATUS_OK,
        include_cal=include_cal,
        derived=derived,
        chi2=best_chi2,
        chi2_stat=chi2_stat,
        cens_deviance=best_dev,
        n_limit_exceeded=n_exceed,
        dust_model=model_index,
        optimizer_status=int(opt_res.status),
        temp_at_lo_bound=abs(temp - TEMP_LO) <= TEMP_BOUND_ATOL,
        temp_at_hi_bound=abs(temp - TEMP_HI) <= TEMP_BOUND_ATOL,
        jac_rank=rank,
        jac_condition=cond,
        n_trial_error=n_trial_error,
        n_trial_accepted=n_trial_accepted,
    )


def fit_source_w34_required(
    phot: SourcePhotometry, *, include_cal: bool = True, cosmo
) -> LinearFitResult:
    """W3/W4-constraint contract: a source without a W3 AND a W4 row fails
    explicitly (w34_missing) instead of being fitted with the band omitted.
    Missing optical keeps its own no_optical failure."""
    have = {b.band for b in phot.bands}
    has_optical = any(b.band not in IR_BANDS for b in phot.bands)
    if has_optical and not all(b in have for b in W34_BANDS):
        return _result(phot, status=STATUS_W34_MISSING, include_cal=include_cal)
    return fit_source(phot, include_cal=include_cal, cosmo=cosmo)


def result_row(result: LinearFitResult) -> dict:
    return {
        "source_id": result.source_id,
        "z": result.z,
        "status": result.status,
        "success": result.success,
        "nband": result.nband,
        "n_optical": result.n_optical,
        "n_ir": result.n_ir,
        "ndof": result.ndof,
        "include_cal": result.include_cal,
        "chi2": result.chi2,
        "chi2_stat": result.chi2_stat,
        "dust_model": result.dust_model,
        "optimizer_status": result.optimizer_status,
        "temp_at_lo_bound": result.temp_at_lo_bound,
        "temp_at_hi_bound": result.temp_at_hi_bound,
        "jac_rank": result.jac_rank,
        "jac_condition": result.jac_condition,
        "n_trial_error": result.n_trial_error,
        "n_trial_accepted": result.n_trial_accepted,
        "disk_amp": result.disk_amp,
        "dust_temp": result.dust_temp,
        "dust_lbol": result.dust_lbol,
        "av_smc": result.av_smc,
        "av_physical": result.av_physical,
        "cold_dust": result.cold_dust,
        "log_l5100": result.log_l5100,
        "l_dust_1to3": result.l_dust_1to3,
        "log_cf": result.log_cf,
        "n_censored": result.n_censored,
        "cens_deviance": result.cens_deviance,
        "n_limit_exceeded": result.n_limit_exceeded,
        "error_policy": result.error_policy,
    }
