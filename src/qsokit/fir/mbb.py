"""Cold modified blackbody plus an AGN dust template, redshift-mixed.

Beta, template index, Monte Carlo count and the luminosity-distance
cosmology are arguments. L_IR is the cold component only.
"""

from __future__ import annotations

import numpy as np
from astropy import constants as const
from astropy import units as u
from scipy.optimize import curve_fit

from qsokit.constants import KAPPA_850
from qsokit.sed.models import dust_models, trapz_compat

ALL_BANDS_9 = np.array([3.4, 4.6, 12.0, 22.0, 100.0, 160.0, 250.0, 350.0, 500.0])
BAND_NAMES_9 = (
    "W1",
    "W2",
    "W3",
    "W4",
    "100um",
    "160um",
    "250um",
    "350um",
    "500um",
)
H = const.h.value
KB = const.k_B.value
C = const.c.value
MSUN = const.M_sun.value
LSUN = const.L_sun.value
LAM0 = 850e-6
NU0 = C / LAM0


def planck_nu(nu, temp):
    x = H * nu / (KB * temp)
    return 2 * H * nu**3 / C**2 / np.expm1(x)


def mbb_flux_mjy(lam_obs_um, td, log_md, z, dl_m, beta):
    nu_obs = C / (np.asarray(lam_obs_um) * 1e-6)
    nu_rest = nu_obs * (1 + z)
    kappa = KAPPA_850 * (nu_rest / NU0) ** beta
    md = 10**log_md * MSUN
    s = (1 + z) * md * kappa * planck_nu(nu_rest, td) / dl_m**2
    return s * 1e29


def mbb_flux_mjy_zmix(lam_obs_um, td, log_md, z_arr, dl_m_arr, weights, beta):
    lam = np.atleast_1d(np.asarray(lam_obs_um, dtype=float))
    z_arr = np.asarray(z_arr, dtype=float)
    dl_m_arr = np.asarray(dl_m_arr, dtype=float)
    w = np.asarray(weights, dtype=float)
    nu_obs = C / (lam * 1e-6)
    nu_rest = nu_obs[None, :] * (1 + z_arr[:, None])
    kappa = KAPPA_850 * (nu_rest / NU0) ** beta
    md = 10**log_md * MSUN
    s_i = (1 + z_arr[:, None]) * md * kappa * planck_nu(nu_rest, td)
    s_i = s_i / dl_m_arr[:, None] ** 2
    s_avg = np.average(s_i, axis=0, weights=w) * 1e29
    return s_avg if np.ndim(lam_obs_um) else float(s_avg[0])


def mbb_flux_mjy_members(lam_obs_um, td, log_md, z_arr, dl_m_arr, beta):
    """Per-member cold-MBB fluxes: (n_members, n_bands) mJy, no averaging.

    Row i is the model flux of member i at its own (z, D_L), so the predicted
    bin flux can be reduced with the same statistic as the stack estimator.
    """
    lam = np.atleast_1d(np.asarray(lam_obs_um, dtype=float))
    z_arr = np.asarray(z_arr, dtype=float)
    dl_m_arr = np.asarray(dl_m_arr, dtype=float)
    nu_obs = C / (lam * 1e-6)
    nu_rest = nu_obs[None, :] * (1 + z_arr[:, None])
    kappa = KAPPA_850 * (nu_rest / NU0) ** beta
    md = 10**log_md * MSUN
    s_i = (1 + z_arr[:, None]) * md * kappa * planck_nu(nu_rest, td)
    s_i = s_i / dl_m_arr[:, None] ** 2
    return s_i * 1e29


def luminosities(td, log_md, beta):
    lam = np.logspace(np.log10(8e-6), np.log10(1000e-6), 3000)
    nu = C / lam
    kappa = KAPPA_850 * (nu / NU0) ** beta
    lnu = 4 * np.pi * 10**log_md * MSUN * kappa * planck_nu(nu, td)
    l_ir = -trapz_compat(lnu, x=nu)
    mask = lam >= 40e-6
    l_fir = -trapz_compat(lnu[mask], x=nu[mask])
    return l_ir / LSUN, l_fir / LSUN


# F_ν [mJy] = F_λ [erg s⁻¹ cm⁻² Å⁻¹] × λ[Å]² / c[Å s⁻¹] × 10²⁶
_C_ANGSTROM_S = 2.99792458e18
_FLAMBDA_TO_MJY = 1.0e26 / _C_ANGSTROM_S


def agn_template_flux_mjy_zmix(
    lam_obs_um, log10_a, template_idx, z_arr, dl_cm_arr, weights
):
    """Redshift-mixed AGN template. ``lam_obs_um`` may be scalar or 1-D."""
    lam = np.atleast_1d(np.asarray(lam_obs_um, dtype=float))
    z_arr = np.asarray(z_arr, dtype=float)
    dl_cm_arr = np.asarray(dl_cm_arr, dtype=float)
    w = np.asarray(weights, dtype=float)
    lam_rest = lam[None, :] / (1.0 + z_arr[:, None])
    shape = dust_models[template_idx](lam_rest)
    y = (10.0 ** float(log10_a)) * np.asarray(shape, dtype=float)
    lam_aa = lam * 1.0e4
    f_lambda = y / (4.0 * np.pi * dl_cm_arr[:, None] ** 2 * lam_aa[None, :])
    f_mjy = f_lambda * (lam_aa[None, :] ** 2) * _FLAMBDA_TO_MJY
    avg = np.average(f_mjy, axis=0, weights=w)
    if np.ndim(lam_obs_um) == 0:
        return float(avg[0])
    return avg


def agn_template_flux_mjy_members(lam_obs_um, log10_a, template_idx, z_arr, dl_cm_arr):
    """Per-member AGN template fluxes: (n_members, n_bands) mJy, no averaging."""
    lam = np.atleast_1d(np.asarray(lam_obs_um, dtype=float))
    z_arr = np.asarray(z_arr, dtype=float)
    dl_cm_arr = np.asarray(dl_cm_arr, dtype=float)
    lam_rest = lam[None, :] / (1.0 + z_arr[:, None])
    shape = dust_models[template_idx](lam_rest)
    y = (10.0 ** float(log10_a)) * np.asarray(shape, dtype=float)
    lam_aa = lam * 1.0e4
    f_lambda = y / (4.0 * np.pi * dl_cm_arr[:, None] ** 2 * lam_aa[None, :])
    return f_lambda * (lam_aa[None, :] ** 2) * _FLAMBDA_TO_MJY


def sed_flux_mjy_members(
    lam_um,
    td,
    log_md,
    log10_a,
    z_arr,
    *,
    beta_cold: float,
    template_idx: int,
    cosmo,
):
    """(total, cold, nuclear) per-member matrices, each (n_members, n_bands) mJy."""
    lam = np.atleast_1d(np.asarray(lam_um, dtype=float))
    z_arr = np.asarray(z_arr, dtype=float)
    dl_m = cosmo.luminosity_distance(z_arr).to(u.m).value
    cold = mbb_flux_mjy_members(lam, td, log_md, z_arr, dl_m, beta_cold)
    nuclear = agn_template_flux_mjy_members(
        lam, log10_a, template_idx, z_arr, dl_m * 100.0
    )
    return cold + nuclear, cold, nuclear


def predicted_flux_9band(
    td,
    log_md,
    log10_a,
    z_list,
    w_list,
    *,
    estimator: str = "legacy",
    w_bol_list=None,
    beta_cold: float,
    template_idx: int,
    cosmo,
) -> np.ndarray:
    """Forward-model 9-band bin fluxes reduced with the stack estimator.

    legacy: inverse-Lbol weighted mean (identical to the zmix average).
    A: median(f_i). B: median(f_i / w_i) * median(w_i) with w_i the
    bolometric flux of each member (``w_bol_list`` per band).
    """
    from qsokit.fir.estimators import estimate_A_fluxes, estimate_B, parse_estimator

    est = parse_estimator(estimator)
    out = np.full(len(ALL_BANDS_9), np.nan)
    for j, lam in enumerate(ALL_BANDS_9):
        z = z_list[j]
        z = np.empty(0) if z is None else np.asarray(z, dtype=float)
        if z.size == 0:
            continue
        total, _, _ = sed_flux_mjy_members(
            lam,
            td,
            log_md,
            log10_a,
            z,
            beta_cold=beta_cold,
            template_idx=template_idx,
            cosmo=cosmo,
        )
        col = total[:, 0]
        if est == "legacy":
            out[j] = float(np.average(col, weights=np.asarray(w_list[j], dtype=float)))
        elif est in ("A", "median"):
            out[j] = float(estimate_A_fluxes(col))
        else:
            out[j] = float(estimate_B(col, np.asarray(w_bol_list[j], dtype=float)))
    return out


def eval_sed_zmix(
    lam_um,
    td,
    log_md,
    log10_a,
    z_arr,
    weights,
    *,
    beta_cold: float,
    template_idx: int,
    cosmo,
):
    """Cold MBB plus an AGN template, inverse-Lbol redshift mix. Fluxes in mJy."""
    lam = np.asarray(lam_um, dtype=float)
    z_arr = np.asarray(z_arr, dtype=float)
    weights = np.asarray(weights, dtype=float)
    dl_m = cosmo.luminosity_distance(z_arr).to(u.m).value
    cold = np.asarray(
        mbb_flux_mjy_zmix(lam, td, log_md, z_arr, dl_m, weights, beta_cold),
        dtype=float,
    )
    nuclear = np.asarray(
        agn_template_flux_mjy_zmix(
            lam, log10_a, template_idx, z_arr, dl_m * 100.0, weights
        ),
        dtype=float,
    )
    return cold + nuclear, cold, nuclear


def band_ok(flux, err) -> np.ndarray:
    flux = np.asarray(flux, dtype=float)
    err = np.asarray(err, dtype=float)
    return np.isfinite(flux) & np.isfinite(err) & (err > 0)


def distances_m(z_list, ok: np.ndarray, *, cosmo):
    """Skip luminosity_distance when the band is masked or z_list is empty."""
    out = []
    for j, z in enumerate(z_list):
        z = np.asarray(z, dtype=float)
        if (not ok[j]) or z.size == 0:
            out.append(None)
        else:
            out.append(cosmo.luminosity_distance(z).to(u.m).value)
    return out


_FIT_BOUNDS = ([10.0, 5.0, 38.0], [60.0, 11.0, 48.0])
_FIT_P0 = [25.0, 8.5, 45.0]


def _bind_model(
    z_list,
    d_l,
    d_l_cm,
    w_list,
    beta_cold,
    template_idx,
    estimator="legacy",
    w_bol_list=None,
):
    """Bin-flux model. legacy: inverse-Lbol weighted z-mix. A/B: per-member
    fluxes at each member's own z, reduced with the stack estimator."""
    if estimator != "legacy":
        from qsokit.fir.estimators import estimate_A_fluxes, estimate_B

        if estimator == "B" and w_bol_list is None:
            raise ValueError("estimator B needs w_bol_list")

    def model(idx, t_cold, log_m_cold, log10_a):
        idx = np.atleast_1d(idx).astype(int)
        out = np.empty(len(idx))
        for k, j in enumerate(idx):
            lam = ALL_BANDS_9[j]
            if estimator != "legacy":
                col = (
                    mbb_flux_mjy_members(
                        lam, t_cold, log_m_cold, z_list[j], d_l[j], beta_cold
                    )
                    + agn_template_flux_mjy_members(
                        lam, log10_a, template_idx, z_list[j], d_l_cm[j]
                    )
                )[:, 0]
                if estimator in ("A", "median"):
                    out[k] = estimate_A_fluxes(col)
                else:
                    out[k] = estimate_B(col, np.asarray(w_bol_list[j], dtype=float))
                continue
            out[k] = mbb_flux_mjy_zmix(
                lam, t_cold, log_m_cold, z_list[j], d_l[j], w_list[j], beta_cold
            ) + agn_template_flux_mjy_zmix(
                lam, log10_a, template_idx, z_list[j], d_l_cm[j], w_list[j]
            )
        return out

    return model


def _mc_chunk(payload):
    """Fit one chunk of flux perturbations. Top-level so spawn can pickle it."""
    (
        f_perts,
        band_idx,
        err,
        p0,
        z_list,
        d_l,
        d_l_cm,
        w_list,
        beta_cold,
        template_idx,
        estimator,
        w_bol_list,
    ) = payload
    model = _bind_model(
        z_list, d_l, d_l_cm, w_list, beta_cold, template_idx, estimator, w_bol_list
    )
    rows = []
    for f_pert in np.asarray(f_perts, dtype=float):
        try:
            p, _ = curve_fit(
                model,
                band_idx,
                f_pert,
                p0=p0,
                sigma=err,
                absolute_sigma=True,
                bounds=_FIT_BOUNDS,
                maxfev=40000,
            )
            rows.append(np.asarray(p, dtype=float))
        except RuntimeError:
            continue
    return rows


def _perturbations(flux, err, n_mc: int, seed: int, perturb_mask=None) -> np.ndarray:
    rng = np.random.default_rng(seed)
    mask = (
        np.ones(flux.size, dtype=bool)
        if perturb_mask is None
        else np.asarray(perturb_mask, dtype=bool)
    )
    out = np.empty((n_mc, flux.size), dtype=float)
    for i in range(n_mc):
        noise = rng.normal(0, err)
        out[i] = flux + np.where(mask, noise, 0.0)
    return out


def _mc_rows(f_perts, band_idx, err, p0, model_args, *, pool=None, n_proc: int = 1):
    payload_tail = (band_idx, err, p0, *model_args)
    n_mc = int(f_perts.shape[0])
    if n_mc == 0:
        return []
    use_pool = pool is not None and int(n_proc) > 1 and n_mc > 1
    if not use_pool:
        return _mc_chunk((f_perts, *payload_tail))
    n_split = max(1, min(int(n_proc), n_mc))
    chunks = [c for c in np.array_split(f_perts, n_split) if len(c)]
    rows = []
    for part in pool.imap(_mc_chunk, [(c, *payload_tail) for c in chunks]):
        rows.extend(part)
    return rows


def fit_one_bin_9band_agn_template_zmix(
    flux_9_mjy,
    err_9_mjy,
    z_list,
    w_list,
    *,
    fit_err_9_mjy=None,
    beta_cold: float,
    template_idx: int,
    n_mc: int,
    cosmo,
    seed: int = 42,
    pool=None,
    n_proc: int = 1,
    perturb_bands=None,
    estimator: str = "legacy",
    w_bol_list=None,
):
    """Fit one bin. ``perturb_bands`` declares which bands the MC perturbs.

    ``estimator`` A/B fits (and MC-refits) the forward model reduced with the
    same statistic as the stack: per-member f_i at each member's z, then
    median(f_i) or median(f_i/b_i)*median(b_i) (``w_bol_list`` = b_i per band).
    legacy keeps the inverse-Lbol weighted z-mix unchanged.

    ``perturb_bands=None`` (legacy) perturbs EVERY fitted (ok) band with its
    bootstrap error — all 9 bands when all are ok, WISE included. An explicit
    iterable of band names from ``BAND_NAMES_9`` restricts the perturbation to
    those bands; the remaining fitted bands stay at their nominal flux during
    the MC. The resolved list is returned as ``result["perturb_bands"]`` so
    the caller must state the contract in provenance; historical Methods
    wordings (H-ATLAS-only vs all-9) are not silently inherited.
    """
    flux_in = np.asarray(flux_9_mjy, dtype=float)
    err_in = np.asarray(err_9_mjy, dtype=float)
    fit_err_in = (
        err_in if fit_err_9_mjy is None else np.asarray(fit_err_9_mjy, dtype=float)
    )
    if fit_err_in.shape != err_in.shape:
        raise ValueError("fit_err_9_mjy must match err_9_mjy")
    ok = band_ok(flux_in, err_in) & band_ok(flux_in, fit_err_in)
    flux, err = flux_in[ok], err_in[ok]
    fit_err = fit_err_in[ok]
    d_l = distances_m(z_list, ok, cosmo=cosmo)
    d_l_cm = [d * 100.0 if d is not None else None for d in d_l]
    band_idx = np.arange(len(ALL_BANDS_9))[ok]
    names_ok = [BAND_NAMES_9[j] for j in band_idx]
    if perturb_bands is None:
        perturb_mask = np.ones(len(band_idx), dtype=bool)
        perturb_resolved = list(names_ok)
    else:
        names = [str(x) for x in perturb_bands]
        unknown = sorted(set(names) - set(BAND_NAMES_9))
        if unknown:
            raise ValueError(
                f"unknown perturb_bands {unknown}; expected from {list(BAND_NAMES_9)}"
            )
        not_fitted = sorted(set(names) - set(names_ok))
        if not_fitted:
            raise ValueError(f"perturb_bands {not_fitted} are masked, not fitted")
        perturb_mask = np.array([nm in names for nm in names_ok], dtype=bool)
        perturb_resolved = [nm for nm in names_ok if nm in names]
    n_params = 3
    dof = int(ok.sum()) - n_params
    model_args = (
        z_list,
        d_l,
        d_l_cm,
        w_list,
        beta_cold,
        template_idx,
        estimator,
        w_bol_list,
    )
    model = _bind_model(*model_args)
    popt, _ = curve_fit(
        model,
        band_idx,
        flux,
        p0=_FIT_P0,
        sigma=fit_err,
        absolute_sigma=True,
        bounds=_FIT_BOUNDS,
        maxfev=40000,
    )
    chi2 = float(np.sum(((flux - model(band_idx, *popt)) / fit_err) ** 2))
    t_c, log_m, log10_a = popt
    lir, lfir = luminosities(t_c, log_m, beta_cold)
    f_perts = _perturbations(flux, err, int(n_mc), seed, perturb_mask)
    rows = _mc_rows(
        f_perts, band_idx, fit_err, popt, model_args, pool=pool, n_proc=n_proc
    )
    mc = np.array(rows) if rows else np.empty((0, 3))
    if len(mc):
        lir_mc = np.array([luminosities(tc, lm, beta_cold)[0] for tc, lm, _ in mc])
        lo, mid, hi = np.percentile(lir_mc, [16, 50, 84])
        lir_err = (mid - lo, hi - mid)
    else:
        lir_err = (np.nan, np.nan)
    return {
        "Td": float(t_c),
        "logMd": float(log_m),
        "log10_A_agn": float(log10_a),
        "LIR": float(lir),
        "LFIR": float(lfir),
        "LIR_err": lir_err,
        "chi2": chi2,
        "dof": dof,
        "n_ok": int(ok.sum()),
        "template_idx": template_idx,
        "perturb_bands": perturb_resolved,
        "estimator": estimator,
        "popt": popt,
        "mc": mc,
    }


def _json_float(value) -> float | None:
    v = float(value)
    return v if np.isfinite(v) else None


def residuals_from_saved_params(
    flux_9_mjy,
    err_9_mjy,
    fit_err_9_mjy,
    z_list,
    w_list,
    td,
    log_md,
    log10_a,
    *,
    beta_cold: float,
    template_idx: int,
    cosmo,
) -> dict:
    """Per-band residual of a saved 9-band MBB. Does not refit or change errors."""
    flux = np.asarray(flux_9_mjy, dtype=float)
    err = np.asarray(err_9_mjy, dtype=float)
    fit_err = np.asarray(fit_err_9_mjy, dtype=float)
    if fit_err.shape != flux.shape or err.shape != flux.shape:
        raise ValueError("flux/err/fit_err shape mismatch")
    if flux.size != len(ALL_BANDS_9):
        raise ValueError("expected 9 bands")
    ok = band_ok(flux, err) & band_ok(flux, fit_err)
    d_l = distances_m(z_list, ok, cosmo=cosmo)
    d_l_cm = [d * 100.0 if d is not None else None for d in d_l]
    pred = np.full(len(ALL_BANDS_9), np.nan)
    cold = np.full(len(ALL_BANDS_9), np.nan)
    nuclear = np.full(len(ALL_BANDS_9), np.nan)
    for j in np.where(ok)[0]:
        lam = ALL_BANDS_9[j]
        cold[j] = mbb_flux_mjy_zmix(
            lam, td, log_md, z_list[j], d_l[j], w_list[j], beta_cold
        )
        nuclear[j] = agn_template_flux_mjy_zmix(
            lam, log10_a, template_idx, z_list[j], d_l_cm[j], w_list[j]
        )
        pred[j] = cold[j] + nuclear[j]
    resid = flux - pred
    pull = np.full(len(ALL_BANDS_9), np.nan)
    pull[ok] = resid[ok] / fit_err[ok]
    lir, lfir = luminosities(td, log_md, beta_cold)
    bands = []
    for j, name in enumerate(BAND_NAMES_9):
        bands.append(
            {
                "name": name,
                "lam_um": float(ALL_BANDS_9[j]),
                "ok": bool(ok[j]),
                "flux_mJy": _json_float(flux[j]),
                "err_bootstrap_mJy": _json_float(err[j]),
                "fit_err_mJy": _json_float(fit_err[j]),
                "model_mJy": _json_float(pred[j]),
                "cold_mJy": _json_float(cold[j]),
                "nuclear_mJy": _json_float(nuclear[j]),
                "resid_mJy": _json_float(resid[j]),
                "pull_fit": _json_float(pull[j]),
            }
        )
    return {
        "chi2_rec": float(np.sum(pull[ok] ** 2)) if ok.any() else np.nan,
        "n_ok": int(ok.sum()),
        "dof": int(ok.sum()) - 3,
        "LIR_rec": float(lir),
        "LFIR_rec": float(lfir),
        "chi2_w1w2": float(np.nansum(pull[:2] ** 2)),
        "chi2_w3w4": float(np.nansum(pull[2:4] ** 2)),
        "chi2_fir": float(np.nansum(pull[4:] ** 2)),
        "bands": bands,
    }
