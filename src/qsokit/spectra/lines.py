"""[O II] + [Ne V] 10-parameter model and MCMC chain reduction."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from qsokit.errors import ContractError
from qsokit.spectra._assets import packaged_template
from qsokit.spectra.composite import WW
from qsokit.spectra.continuum import fit_nev, fit_oii, get_line_nev, get_line_oii
from qsokit.spectra.gauss import l2v, multi_gauss, v2l

PARAM_BOUNDS = [
    (1e-6, 2.0),
    (0.372, 0.374),
    (1e-7, 2e-3),
    (1e-6, 2.0),
    (1e-6, 2.0),
    (0.0, 2.0),
    (0.341, 0.344),
    (0.342, 0.3432),
    (1e-7, 2e-3),
    (1e-3, 2e-3),
]
_NBR_MU = 0.5585639467016563
_NBR_STD = 0.028163572195823106
OII_REF_UM = 0.3729
NEV_REF_UM = 0.3426
# Line centers (rest Å) used for coverage straddle statistics and figures.
OII_CENTER_A = 3728.82
NEV_CENTER_A = 3425.86
LINE_FLUX_POSTPROCESS_VERSION = "lambda_flambda_gaussian_v3"
DEFAULT_P0 = np.array([1.0, 0.3727, 1e-4, 0.4, 0.2, 0.3, 0.342, 0.3426, 2e-4, 1.5e-3])


def get_line_args(flux, err, ww=WW):
    ss = [ww, flux, err]
    return get_line_oii(ss, fit_oii(ss)), get_line_nev(ss, fit_nev(ss))


def initial_fit(line_args, p0s):
    args = (
        line_args[0][0],
        line_args[0][1],
        line_args[0][2],
        line_args[1][0],
        line_args[1][1],
        line_args[1][2],
    )
    p0 = np.asarray(p0s[0], dtype=float)
    res0 = get_residual(p0, *args)
    for p in p0s[1:]:
        res = get_residual(p, *args)
        if res < res0:
            p0 = np.asarray(p, dtype=float)
            res0 = res
    import scipy.optimize as opt

    result = opt.minimize(get_residual, p0, args=args, bounds=PARAM_BOUNDS, tol=1e-4)
    return result.x


def run_mcmc(
    line_args,
    p0,
    *,
    n_walkers: int,
    n_steps: int,
    discard: int,
    thin: int,
):
    import emcee

    (xs_oii, ys_oii, yerr_oii), (xs_nev, ys_nev, yerr_nev) = line_args
    args = (xs_oii, ys_oii, yerr_oii, xs_nev, ys_nev, yerr_nev)
    if n_steps <= discard:
        discard = max(0, n_steps // 3)
    pos = np.asarray(p0, dtype=float) + 1e-4 * np.random.randn(n_walkers, 10)
    sampler = emcee.EnsembleSampler(n_walkers, 10, log_prob_mcmc, args=args)
    sampler.run_mcmc(pos, n_steps, progress=False)
    return sampler.get_chain(discard=discard, thin=thin, flat=True)


def load_p0s(path: Path | None = None) -> np.ndarray:
    candidates = []
    if path is not None:
        candidates.append(Path(path))
    candidates.append(packaged_template("p0s_highl.npy"))
    for cand in candidates:
        if cand.is_file():
            return np.load(cand)
    rng = np.random.default_rng(0)
    scale = np.array([0.2, 1e-4, 2e-5, 0.1, 0.1, 0.1, 1e-4, 1e-4, 2e-5, 1e-4])
    bank = np.tile(DEFAULT_P0, (16, 1))
    bank[1:] += rng.normal(0.0, 1.0, (15, 10)) * scale
    for i, (lo, hi) in enumerate(PARAM_BOUNDS):
        bank[:, i] = np.clip(bank[:, i], lo + 1e-12, hi - 1e-12)
    return bank


def get_residual(params, xs_oii, ys_oii, yerr_oii, xs_nev, ys_nev, yerr_nev):
    (
        a1_oii,
        mu1_oii,
        sigma_oii,
        a1_nev,
        a2_nev,
        a3_nev,
        mu2_nev,
        mu3_nev,
        sigma2_nev,
        sigma3_nev,
    ) = params
    a2_oii = a1_oii * 1.5
    mu1_nev = v2l(0.3425881, l2v(0.3726032, mu1_oii))
    mu2_oii = mu1_oii + (0.37288 - 0.37261)
    sigma1_nev = sigma_oii / 0.3729 * 0.3426
    oii_res = np.sum(
        (
            (
                ys_oii
                - multi_gauss(
                    xs_oii,
                    a1_oii,
                    mu1_oii,
                    sigma_oii,
                    a2_oii,
                    mu2_oii,
                    sigma_oii,
                )
            )
            / yerr_oii
        )
        ** 2
    )
    nev_res = np.sum(
        (
            (
                ys_nev
                - multi_gauss(
                    xs_nev,
                    a1_nev,
                    mu1_nev,
                    sigma1_nev,
                    a2_nev,
                    mu2_nev,
                    sigma2_nev,
                    a3_nev,
                    mu3_nev,
                    sigma3_nev,
                )
            )
            / yerr_nev
        )
        ** 2
    )
    return oii_res + nev_res


def log_prob_mcmc(params, xs_oii, ys_oii, yerr_oii, xs_nev, ys_nev, yerr_nev):
    for (low, high), param in zip(PARAM_BOUNDS, params, strict=True):
        if param <= low or param >= high:
            return -np.inf
    a2_nev, a3_nev, sigma2_nev, sigma3_nev = (
        params[4],
        params[5],
        params[8],
        params[9],
    )
    b1 = a2_nev * sigma2_nev
    b2 = a3_nev * sigma3_nev
    nbr_prior = -0.5 * ((b1 / b2 - _NBR_MU) / _NBR_STD) ** 2 - np.log(
        _NBR_STD * np.sqrt(2 * np.pi)
    )
    return (
        -0.5 * get_residual(params, xs_oii, ys_oii, yerr_oii, xs_nev, ys_nev, yerr_nev)
        + nbr_prior
    )


def to_gaussian_components(params):
    """Decompose the 10-parameter vector into [O II] and [Ne V] Gaussians.

    Ported from the historical ``qso_sfr.line_fitting.to_gaussian_components``.
    """
    (
        a1_oii,
        mu1_oii,
        sigma_oii,
        a1_nev,
        a2_nev,
        a3_nev,
        mu2_nev,
        mu3_nev,
        sigma2_nev,
        sigma3_nev,
    ) = params
    a2_oii = a1_oii * 1.5
    mu1_nev = v2l(0.3425881, l2v(0.3726032, mu1_oii))
    mu2_oii = mu1_oii + (0.37288 - 0.37261)
    sigma1_nev = sigma_oii / 0.3729 * 0.3426
    oii = (a1_oii, mu1_oii, sigma_oii, a2_oii, mu2_oii, sigma_oii)
    nev = (
        a1_nev,
        mu1_nev,
        sigma1_nev,
        a2_nev,
        mu2_nev,
        sigma2_nev,
        a3_nev,
        mu3_nev,
        sigma3_nev,
    )
    return oii, nev


def fluxes_from_params(chain, *, nlr_r_fid: float):
    """Convert the fitted normalized lambda-F_lambda Gaussians to line fluxes."""
    a1_oii = chain[..., 0]
    sigma_oii = chain[..., 2]
    a1_nev = chain[..., 3]
    a2_nev = chain[..., 4]
    a3_nev = chain[..., 5]
    sigma2_nev = chain[..., 8]
    sigma3_nev = chain[..., 9]
    sigma1_nev = sigma_oii / OII_REF_UM * NEV_REF_UM
    flux_oii = (a1_oii + a1_oii * 1.5) * sigma_oii * np.sqrt(2 * np.pi) / OII_REF_UM
    flux_nev_narrow = a1_nev * sigma1_nev * np.sqrt(2 * np.pi) / NEV_REF_UM
    flux_nev_broad = (
        (a2_nev * sigma2_nev + a3_nev * sigma3_nev) * np.sqrt(2 * np.pi) / NEV_REF_UM
    )
    oii0 = flux_oii - nlr_r_fid * flux_nev_narrow
    return flux_oii, flux_nev_narrow, flux_nev_broad, oii0


def line_flux_postprocess_contract() -> dict:
    """Serializable contract for derived line-flux products made from a chain."""
    return {
        "version": LINE_FLUX_POSTPROCESS_VERSION,
        "estimator": "per_bootstrap_chain_posterior_median_then_percentile_16_50_84",
        "pooled_posterior": False,
        "spectrum_units": "normalized_lambda_F_lambda",
        "gaussian_flux": "amplitude * sigma_lambda * sqrt(2*pi) / lambda_ref",
        "oii_ref_um": OII_REF_UM,
        "nev_ref_um": NEV_REF_UM,
        "nev_narrow_sigma": "sigma_oii * nev_ref_um / oii_ref_um",
    }


def process_mcmc_chain(chain, *, nlr_r_fid: float):
    """Reduce a 4-D chain to (n_bins, 3) percentile arrays per flux.

    Estimator: every bootstrap chain is first reduced to the posterior
    median of each derived line flux (derived per posterior sample, never
    from parameter medians); the reported 16/50/84 percentiles are taken
    across the n_boot chain medians. Chains are never pooled/flattened.
    """
    chain = np.asarray(chain)
    if chain.dtype == object or chain.dtype.kind != "f":
        raise ContractError("MCMC chain must be float, not object")
    if chain.ndim != 4 or chain.shape[-1] != 10:
        raise ContractError(
            f"MCMC chain shape must be (n_bins, n_boot, n_flat, 10), got {chain.shape}"
        )
    flux_oii, flux_nevn, flux_nevb, oii0 = fluxes_from_params(
        chain, nlr_r_fid=nlr_r_fid
    )
    out = []
    for derived in (flux_oii, flux_nevn, flux_nevb, oii0):
        meds = np.nanmedian(derived, axis=-1)
        perc = np.nanpercentile(meds, [16, 50, 84], axis=-1).T
        out.append(np.asarray(perc, dtype=np.float64))
    return tuple(out)
