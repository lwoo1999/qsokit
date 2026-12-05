"""Flux-space population likelihood and per-source moments for W2 excess ratios."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from math import exp, sqrt

import numpy as np
import pandas as pd
from scipy.optimize import brentq, minimize, minimize_scalar
from scipy.special import ndtr

from qsokit.errors import ContractError
from qsokit.table import SourceTable

from .kernels import KernelSet, mixture_logpdf
from .twins import _require

_SQRT2PI = sqrt(2 * np.pi)


@dataclass(frozen=True, kw_only=True)
class ModelGrid:
    """Gaussian integration bins with an explicit zero-amplitude node."""

    main_min: float
    main_max: float
    main_count: int
    tail_min: float
    tail_step: float

    def arrays(self):
        if not (
            self.tail_min < self.main_min < self.main_max
            and self.tail_step > 0
            and self.main_count >= 2
        ):
            raise ContractError("Invalid integration grid")
        nodes = np.r_[
            -np.inf,
            np.arange(self.tail_min, self.main_min, self.tail_step),
            np.linspace(self.main_min, self.main_max, self.main_count),
        ]
        edges = np.r_[-np.inf, self.tail_min, (nodes[1:-1] + nodes[2:]) / 2, np.inf]
        return nodes, edges


@dataclass(frozen=True, kw_only=True)
class FitConfig:
    """Bounds, starting points and optimizer settings (start sigmas are linear)."""

    grid: ModelGrid
    mu_bounds: tuple[float, float]
    sigma_bounds: tuple[float, float]
    start: tuple[float, float]
    coarse_mu: tuple[float, ...]
    coarse_sigma: tuple[float, ...]
    coarse_best: int
    maxiter: int
    ftol: float
    gtol: float
    nm_maxiter: int
    nm_xatol: float
    nm_fatol: float
    n_boot: int
    workers: int

    def __post_init__(self):
        if (
            not self.mu_bounds[0] < self.mu_bounds[1]
            or not 0 < self.sigma_bounds[0] < self.sigma_bounds[1]
        ):
            raise ContractError("Invalid population bounds")
        if self.coarse_best < 0 or self.n_boot < 0 or self.workers < 1:
            raise ContractError("Invalid start or bootstrap counts")
        if any(
            sd <= 0 or not np.isfinite(sd) for sd in (self.start[1], *self.coarse_sigma)
        ):
            raise ContractError("Start sigmas must be finite and positive")


@dataclass(frozen=True, kw_only=True)
class ProfileConfig:
    """Extra starts and profile search settings for the A=0 comparison."""

    coarse_mu: tuple[float, ...]
    coarse_sigma: tuple[float, ...]
    coarse_best: int
    extra_starts: tuple[tuple[float, float], ...]
    mu_probes: tuple[float, ...]
    sigma_probes: int
    lr_target: float
    root_xtol: float


@dataclass(frozen=True)
class GroupFit:
    """Population parameters, objective and optimizer diagnostics."""

    mu: float | None
    sigma: float | None
    nll: float
    optimizer_success: bool
    boundary: str | None
    nelder_mead_check: dict | None


@dataclass(frozen=True)
class PopulationFit:
    """Fitted parameters and source-aligned likelihoods, including A=0."""

    groups: dict[str, GroupFit]
    sources: SourceTable
    bootstrap: dict[str, tuple[GroupFit, ...]]


@dataclass(frozen=True)
class _Context:
    density: np.ndarray
    peak: np.ndarray
    ok: np.ndarray
    log_zero: np.ndarray
    edges: np.ndarray


def _context(inputs, kernels, grid):
    _require(
        inputs,
        (
            "delta_w2",
            "sigma_tot_w2",
            "conv_w2",
            "log_l5100_ha",
            "kernel_layer",
            "match_mask",
        ),
        context="population-model",
    )
    nodes, edges = grid.arrays()
    delta, sigma, conv, log_lum = (
        inputs.frame[key].to_numpy(dtype=float, na_value=np.nan)
        for key in ("delta_w2", "sigma_tot_w2", "conv_w2", "log_l5100_ha")
    )
    with np.errstate(over="ignore"):
        lum = np.where(np.isfinite(log_lum), 10.0**log_lum, np.nan)
    ok = (
        np.isfinite(delta)
        & np.isfinite(sigma)
        & (sigma > 0)
        & np.isfinite(lum)
        & (lum > 0)
        & np.isfinite(conv)
        & (conv > 0)
    )
    modes = pd.to_numeric(inputs.frame["match_mask"], errors="coerce").to_numpy(
        dtype=float, na_value=np.nan
    )[ok]
    layers = inputs.column("kernel_layer")[ok]
    if not np.isin(modes, (0, 1, 2, 3)).all() or any(
        not isinstance(layer, str) or not layer for layer in layers
    ):
        raise ContractError(
            "Finite inputs require a kernel layer and an integral mask in [0, 3]"
        )
    scale = lum[ok] * conv[ok] / sigma[ok]
    d, error = delta[ok], sigma[ok]
    log_density = np.empty((len(d), len(nodes)))
    for layer, mode in sorted(set(zip(layers, modes, strict=True))):
        rows = (layers == layer) & (modes == mode)
        standardized = d[rows] / error[rows]
        log_density[rows] = mixture_logpdf(
            standardized[:, None] - scale[rows, None] * 10**nodes,
            kernels.parameters(layer, int(mode)),
        )
    peak = log_density.max(axis=1)
    return _Context(
        np.exp(log_density - peak[:, None]),
        peak - np.log(error),
        ok,
        log_density[:, 0].copy() - np.log(error),
        edges,
    )


def _masses(mu, sd, edges):
    z = (edges - mu) / sd
    return np.where(z[:-1] > 0, ndtr(-z[:-1]) - ndtr(-z[1:]), np.diff(ndtr(z)))


def _rows(ctx, fit):
    if fit.boundary == "A=0":
        return ctx.log_zero
    with np.errstate(divide="ignore"):
        return np.log(ctx.density @ _masses(fit.mu, fit.sigma, ctx.edges)) + ctx.peak


def _objective(ctx, counts):
    def evaluate(p):
        mu, logsd = p
        sd = exp(logsd)
        z = (ctx.edges - mu) / sd
        pdf = np.exp(-z * z / 2) / _SQRT2PI
        zpdf = np.where(np.isfinite(z), z, 0.0) * pdf
        weight = _masses(mu, sd, ctx.edges)
        likelihood = np.maximum(ctx.density @ weight, 1e-300)
        derivatives = ctx.density @ np.column_stack(
            (-np.diff(pdf) / sd, -np.diff(zpdf))
        )
        return -np.dot(counts, np.log(likelihood)), -(
            (counts / likelihood) @ derivatives
        )

    return evaluate


def _fit(ctx, config, *, profile=None, counts=None, start=None):
    n = len(ctx.peak)
    if not n:
        raise ContractError("No eligible sources in likelihood")
    counts = np.ones(n, dtype=np.int64) if counts is None else counts
    obj = _objective(ctx, counts)
    bounds = [config.mu_bounds, tuple(np.log(config.sigma_bounds))]
    if start is not None:
        starts = [start]
    elif profile is not None:
        coarse = [
            (m, np.log(s)) for m in profile.coarse_mu for s in profile.coarse_sigma
        ]
        starts = sorted(coarse, key=lambda p: obj(p)[0])[: profile.coarse_best]
        starts += [(m, np.log(s)) for m, s in profile.extra_starts]
    else:
        coarse = [
            (m, float(np.log(s))) for m in config.coarse_mu for s in config.coarse_sigma
        ]
        starts = [(config.start[0], np.log(config.start[1]))]
        starts += sorted(coarse, key=lambda p: obj(p)[0])[: config.coarse_best]
    candidates = [
        minimize(
            obj,
            p,
            jac=True,
            method="L-BFGS-B",
            bounds=bounds,
            options={
                "maxiter": config.maxiter,
                "ftol": config.ftol,
                "gtol": config.gtol,
            },
        )
        for p in starts
    ]
    constant = np.dot(counts, ctx.peak)
    fitted = min(
        candidates,
        key=lambda result: result.fun if profile is not None else result.fun - constant,
    )
    nll = fitted.fun - constant
    if profile is not None:
        zero = -np.dot(counts, ctx.log_zero)
        if zero <= nll:
            return GroupFit(None, None, float(zero), True, "A=0", None)
    mu, sigma = float(fitted.x[0]), exp(fitted.x[1])
    check = None
    if start is None and profile is None and config.coarse_best and not fitted.success:
        nm = minimize(
            lambda p: obj(p)[0],
            [mu, np.log(sigma)],
            method="Nelder-Mead",
            options={
                "maxiter": config.nm_maxiter,
                "xatol": config.nm_xatol,
                "fatol": config.nm_fatol,
            },
        )
        check = {
            "success": bool(nm.success),
            "delta_nll": float(nm.fun - constant - nll),
            "delta_mu": float(nm.x[0] - mu),
            "delta_sigma": float(np.exp(nm.x[1]) - sigma),
        }
    return GroupFit(mu, sigma, float(nll), bool(fitted.success), None, check)


def _groups(inputs):
    _require(inputs, ("fit_group",), context="population-model")
    labels = inputs.column("fit_group")
    if any(not isinstance(label, str) or not label for label in labels):
        raise ContractError("fit_group must contain nonempty strings")
    for label in dict.fromkeys(labels):
        yield label, labels == label


def fit_population(
    inputs, kernels: KernelSet, *, config: FitConfig, rng
) -> PopulationFit:
    """Fit one no-slope Gaussian per fit group, in input order within each group."""
    groups, bootstrap = {}, {}
    ll, zero = np.full(len(inputs), np.nan), np.full(len(inputs), np.nan)
    for label, rows in _groups(inputs):
        ctx = _context(SourceTable(inputs.frame.loc[rows]), kernels, config.grid)
        if not ctx.ok.any():
            continue
        fit = groups[label] = _fit(ctx, config)
        good = np.flatnonzero(rows)[ctx.ok]
        ll[good], zero[good] = _rows(ctx, fit), ctx.log_zero
        n = len(ctx.peak)
        counts = [
            np.bincount(rng.integers(n, size=n), minlength=n)
            for _ in range(config.n_boot)
        ]
        if counts:

            def refit(weight, ctx=ctx, fit=fit):
                return _fit(
                    ctx, config, start=[fit.mu, np.log(fit.sigma)], counts=weight
                )

            with ThreadPoolExecutor(max_workers=config.workers) as pool:
                bootstrap[label] = tuple(pool.map(refit, counts))
        else:
            bootstrap[label] = ()
    return PopulationFit(
        groups,
        inputs.assign(
            log_likelihood=ll, log_likelihood_zero=zero, missing_input=np.isnan(zero)
        ),
        bootstrap,
    )


def _mu_profile(ctx, best, fit_config, profile):
    obj = _objective(ctx, np.ones(len(ctx.peak)))
    constant = ctx.peak.sum()
    probes = np.linspace(*np.log(fit_config.sigma_bounds), profile.sigma_probes)

    def at(mu):
        values = np.array([obj([mu, ls])[0] for ls in probes])
        i = int(np.argmin(values))
        opts = [(values[i], probes[i])]
        for i in range(1, len(values) - 1):
            if values[i] <= min(values[i - 1], values[i + 1]) and values[i] < max(
                values[i - 1], values[i + 1]
            ):
                sol = minimize_scalar(
                    lambda ls: obj([mu, ls])[0],
                    bounds=(probes[i - 1], probes[i + 1]),
                    method="bounded",
                )
                opts.append((sol.fun, sol.x))
        value, ls = min(opts)
        return float(2 * (value - constant - best.nll)), exp(ls)

    mus = np.unique(
        np.r_[
            profile.mu_probes,
            best.mu if best.mu is not None else fit_config.mu_bounds[0],
        ]
    )
    curve = [(mu, *at(mu)) for mu in mus]
    accepted = [i for i, row in enumerate(curve) if row[1] <= profile.lr_target]
    upper = None
    if accepted and accepted[-1] < len(curve) - 1:
        i = accepted[-1]
        upper = brentq(
            lambda mu: at(mu)[0] - profile.lr_target,
            mus[i],
            mus[i + 1],
            xtol=profile.root_xtol,
        )
    return upper, curve


def _posterior_stats(ctx, fit):
    sd = fit.sigma
    n = len(ctx.peak)
    mean, var = np.empty(n), np.empty(n)
    for first in range(0, n, 1024):
        sl = slice(first, first + 1024)
        center = np.full(len(mean[sl]), fit.mu)
        z = (ctx.edges - center[:, None]) / sd
        p = np.where(
            z[:, :-1] > 0, ndtr(-z[:, :-1]) - ndtr(-z[:, 1:]), np.diff(ndtr(z), axis=1)
        )
        pdf = np.exp(-z * z / 2) / _SQRT2PI
        zpdf = np.where(np.isfinite(z), z, 0.0) * pdf
        g = ctx.density[sl]
        denom = (p * g).sum(axis=1)
        ok = np.isfinite(denom) & (denom > 0.0)
        moment1 = np.full(len(denom), np.nan)
        moment2 = np.full(len(denom), np.nan)
        num1 = (-np.diff(pdf, axis=1) * g).sum(axis=1)
        num2 = ((p - np.diff(zpdf, axis=1)) * g).sum(axis=1)
        np.divide(num1, denom, out=moment1, where=ok)
        np.divide(num2, denom, out=moment2, where=ok)
        mean[sl] = center + sd * moment1
        var[sl] = sd**2 * np.maximum(moment2 - moment1**2, 0.0)
    return mean, np.sqrt(var), 1.0 - var / sd**2


def posterior(inputs, kernels: KernelSet, fit, *, grid: ModelGrid):
    """Return posterior log-ratio moments using fitted or supplied group priors."""
    groups = fit.groups if isinstance(fit, PopulationFit) else fit
    vals = np.full((3, len(inputs)), np.nan)
    status = np.full(len(inputs), "missing_input", dtype=object)
    for label, rows in _groups(inputs):
        ctx = _context(SourceTable(inputs.frame.loc[rows]), kernels, grid)
        good = np.flatnonzero(rows)[ctx.ok]
        if not len(good):
            continue
        prior = groups.get(label)
        if prior is None:
            raise ContractError(f"No prior for fit group {label!r}")
        if prior.boundary == "A=0":
            status[good] = "zero_amplitude"
            continue
        if not (
            prior.mu is not None
            and np.isfinite(prior.mu)
            and prior.sigma is not None
            and 0 < prior.sigma < np.inf
        ):
            raise ContractError(f"Invalid prior for fit group {label!r}")
        stats = np.asarray(_posterior_stats(ctx, prior), dtype=float)
        finite_post = np.all(np.isfinite(stats), axis=0)
        vals[:, good] = np.where(finite_post[None, :], stats, np.nan)
        status[good] = np.where(finite_post, "ok", "no_support")
    return inputs.assign(
        c_hat=vals[0],
        c_sd=vals[1],
        lambda_info=vals[2],
        fit_status=status,
        missing_input=status == "missing_input",
    )


@dataclass(frozen=True, kw_only=True)
class LinearConfig:
    """Signed linear estimates, trimming, IVW cap and bootstrap choices."""

    trim_fraction: float
    ivw_cap_percentile: float
    min_trim_count: int
    min_count: int
    n_boot: int
    interval: tuple[float, float]
    additive_zero_ratio: float | None


def linear_summary(inputs, *, config: LinearConfig, rng):
    """Summarize signed W2 luminosity ratios with optional zero-point subtraction."""
    _require(
        inputs,
        ("delta_w2", "sigma_tot_w2", "conv_w2", "log_l5100_ha"),
        context="linear-summary",
    )
    d, s, conv, log_l = (
        inputs.frame[key].to_numpy(dtype=float, na_value=np.nan)
        for key in ("delta_w2", "sigma_tot_w2", "conv_w2", "log_l5100_ha")
    )
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        lum = 10.0**log_l
        delta, error = d / conv, s / conv
        ok = (
            np.isfinite(delta / lum)
            & np.isfinite(error)
            & (error > 0)
            & (lum > 0)
            & np.isfinite(lum)
        )
    good = np.flatnonzero(ok & (conv > 0))
    names = ("R_lum", "R_mean", "R_ivw")

    def estimate(idx, offset):
        signal, light, noise = delta[idx], lum[idx], error[idx]
        if offset is not None:
            signal = signal - offset * light
        if config.trim_fraction:
            if len(idx) < config.min_trim_count:
                return len(idx), np.full(3, np.nan)
            ratio = signal / light
            lo, hi = np.percentile(
                ratio, [100 * config.trim_fraction, 100 * (1 - config.trim_fraction)]
            )
            keep = (ratio >= lo) & (ratio <= hi)
            signal, light, noise = signal[keep], light[keep], noise[keep]
        n = len(signal)
        if n < config.min_count:
            return n, np.full(3, np.nan)
        ratio = signal / light
        weights = 1.0 / ((noise / light) ** 2)
        weights = np.minimum(weights, np.percentile(weights, config.ivw_cap_percentile))
        return n, np.array(
            [
                signal.sum() / light.sum(),
                ratio.mean(),
                np.sum(weights * ratio) / np.sum(weights),
            ]
        )

    samples = (
        [good[rng.integers(len(good), size=len(good))] for _ in range(config.n_boot)]
        if len(good)
        else []
    )
    summaries = {}
    offsets = {"raw": None}
    if config.additive_zero_ratio is not None:
        offsets["zero_subtracted"] = config.additive_zero_ratio
    for label, offset in offsets.items():
        n, point = estimate(good, offset)
        draws = np.asarray([estimate(idx, offset)[1] for idx in samples]).reshape(-1, 3)
        summary = {"n": n, **dict(zip(names, point, strict=True))}
        for key, values in zip(names, draws.T, strict=True):
            finite = values[np.isfinite(values)]
            summary[f"{key}_ci"] = (
                np.quantile(finite, config.interval).tolist()
                if len(finite)
                else [None, None]
            )
        summaries[label] = summary
    return summaries
