"""Optical pairing, nuclear injection, and independent W2 validation."""

from collections.abc import Mapping
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

from qsokit.binning import bin_equal_n
from qsokit.constants import AB_NMGY_CGS, C_ANGSTROM_S
from qsokit.errors import ContractError
from qsokit.table import SourceTable

from .model import (
    FitConfig,
    PopulationFit,
    ProfileConfig,
    _context,
    _fit,
    _mu_profile,
    _posterior_stats,
)
from .twins import (
    MASKED_FEATURES,
    OPTICAL_BANDS,
    MatchConfig,
    OpticalConfig,
    _continuum_4000,
    _divide,
    _host_features,
    _line_flux_matrix,
    _nearest,
    _nuclear_4000,
    _nuclear_amplitudes,
    _redshift,
    _require,
    predict_host,
)


def _check_role(sources, expected):
    _require(sources, ("role",), context="control")
    if not sources.frame["role"].eq(expected).fillna(False).all():
        raise ContractError(f"This step requires controls with role={expected!r}")


@dataclass(frozen=True, kw_only=True)
class PairConfig:
    features: tuple[str, ...]
    feature_scales: tuple[float, ...]
    dz: float
    z_slice: float
    candidates: int
    repeats: int
    per_target: int


def pair_controls(targets, controls, *, config: PairConfig, rng):
    """Draw with replacement across repeats and without replacement within each."""
    coords = [*config.features, "z"]
    scales = np.r_[config.feature_scales, config.dz]
    if (
        len(scales) != len(coords)
        or not (np.isfinite(scales) & (scales > 0)).all()
        or not 1 <= config.per_target <= config.candidates
        or config.repeats < 1
    ):
        raise ContractError("Invalid optical pairing scales or draw counts")
    _require(targets, (*coords, "kernel_layer"), context="control-pairing target")
    _require(controls, coords, context="control-pairing")
    if controls.frame.source_id.isin(targets.id_strings()).any():
        raise ContractError("Targets and pairing controls must be disjoint")
    ref = controls.frame[coords].to_numpy() / scales
    good = np.isfinite(ref).all(axis=1)
    search = MatchConfig(
        features=tuple(coords),
        k=config.candidates,
        dz=config.dz,
        z_slice=config.z_slice,
        chunk_size=1,
        mad_scale=1,
    )
    candidate, _ = _nearest(
        ref[good],
        _redshift(controls)[good],
        targets.frame[coords].to_numpy() / scales,
        _redshift(targets),
        search,
        minimum=config.per_target,
    )
    pool = controls.id_strings()[good]
    blocks = []
    replicate = np.repeat(np.arange(config.repeats), config.per_target)
    draw = np.tile(np.arange(config.per_target), config.repeats)
    for target, layer, row in zip(
        targets.id_strings(), targets.column("kernel_layer"), candidate, strict=True
    ):
        available = row[row >= 0]
        if len(available) < config.per_target:
            continue
        chosen = np.empty((config.repeats, config.per_target), dtype=int)
        for i in range(config.repeats):
            chosen[i] = rng.choice(available, config.per_target, replace=False)
        blocks.append(
            pd.DataFrame(
                {
                    "target_source_id": target,
                    "control_source_id": pool[chosen.ravel()],
                    "replicate": replicate,
                    "draw": draw,
                    "kernel_layer": layer,
                }
            )
        )
    return (
        pd.concat(blocks, ignore_index=True)
        if blocks
        else pd.DataFrame(
            columns=[
                "target_source_id",
                "control_source_id",
                "replicate",
                "draw",
                "kernel_layer",
            ]
        )
    )


def _force_mask(sources, mode):
    if mode not in (0, 1, 2, 3):
        raise ContractError("forced_mask must be in [0, 3]")
    columns = {}
    for bit, coord, flag in MASKED_FEATURES:
        if mode & bit:
            columns[coord] = np.full(len(sources), np.nan)
            columns[flag] = np.ones(len(sources), dtype=bool)
    return sources.assign(**columns) if columns else sources


def mask_matched_pairs(pairs, targets, controls, reference, *, match_config):
    """Keep pairs with valid W1 and W2 scores under their target's exact mask."""
    _require(targets, ("match_mask",), context="mask-matching")
    rows = pairs.copy()
    rows["target_mask"] = rows["target_source_id"].map(
        targets.frame.set_index("source_id")["match_mask"]
    )
    if not rows["target_mask"].isin([0, 1, 2, 3]).all():
        raise ContractError("Pair references an unknown target or invalid mask")
    by_id = controls.frame.set_index("source_id", drop=False)
    scores = ["s_w1", "s_w2"]
    for score in scores:
        rows[score] = np.nan
    for mode in sorted(rows["target_mask"].unique()):
        ids = rows.loc[rows["target_mask"].eq(mode), "control_source_id"]
        forced = _force_mask(SourceTable(by_id.loc[ids.unique()]), int(mode))
        flags = forced.column("c_masked").astype(int) + 2 * forced.column(
            "dn_masked"
        ).astype(int)
        selected = SourceTable(forced.frame.loc[flags == mode])
        predicted = predict_host(
            selected,
            reference,
            config=match_config,
            bands=("w1", "w2"),
            return_neighbors=False,
        ).sources.frame.set_index("source_id")
        for score in scores:
            rows.loc[ids.index, score] = ids.map(predicted[score])
    return rows.loc[np.isfinite(rows[scores]).all(axis=1)]


@dataclass(frozen=True, kw_only=True)
class InjectionConfig:
    amplitude_error_dex: float
    forced_mask: int
    w1_w2_color_dex: float
    w1_wavelength_micron: float
    w2_wavelength_micron: float

    def __post_init__(self):
        if (
            not 0 <= self.amplitude_error_dex < np.inf
            or self.forced_mask not in (0, 1, 2, 3)
            or not np.isfinite(self.w1_w2_color_dex)
            or not 0 < self.w1_wavelength_micron < self.w2_wavelength_micron < np.inf
        ):
            raise ContractError("Invalid nuclear injection parameters")


@dataclass(frozen=True)
class InjectionResult:
    sources: SourceTable


def _conversion(z, cosmology, wavelength):
    distance = cosmology.luminosity_distance(z).to_value("cm")
    return 10.0 ** (
        -(
            2 * np.log10(distance)
            + np.log10(4 * np.pi * AB_NMGY_CGS * (C_ANGSTROM_S / 1e4) / wavelength)
        )
    )


def inject_nuclei(
    controls,
    reference,
    *,
    log_l5100,
    c_true,
    recovery_log_l5100,
    cosmology,
    optical_config: OpticalConfig,
    match_config: MatchConfig,
    config: InjectionConfig,
    rng,
    nuclear_line_flux: Mapping[str, object] | None = None,
) -> InjectionResult:
    """Inject optical nuclei, perturb the optical recovery, and predict excesses.

    Input scalars broadcast over controls. Arrays must follow control row
    order. Setting c_true to negative infinity gives exactly zero thermal flux.

    `nuclear_line_flux` optionally maps g/r/z band names to broad-line
    equivalent fluxes in AB-equivalent nanomaggies (scalars or arrays in
    control row order; see `qsokit.sed.photon.line_band_fnu_nmgy`). The line
    flux is added to both the injected and the recovered amplitude without
    `nuclear_scale` or recovery scatter, which apply to the continuum only;
    the D4000 dilution uses the continuum only. `true_amplitude_r` then
    includes the line contribution. Omitting it reproduces the
    continuum-only behavior exactly.
    """
    z = _redshift(controls)
    total_keys = [f"flux_{band}" for band in OPTICAL_BANDS]
    fiber_keys = [f"fiber_flux_{band}" for band in OPTICAL_BANDS]
    _require(
        controls,
        [*total_keys, *fiber_keys, "flux_w1", "flux_w2"],
        context="nuclear-injection",
    )
    log_l = np.broadcast_to(np.asarray(log_l5100, float), z.shape)
    c = np.broadcast_to(np.asarray(c_true, float), z.shape)
    recovery = (
        log_l
        if recovery_log_l5100 is None
        else np.broadcast_to(np.asarray(recovery_log_l5100, float), z.shape)
    )
    if any(
        np.isnan(values).any() or np.isposinf(values).any()
        for values in (log_l, recovery, c)
    ):
        raise ContractError("Injected values must be finite or negative infinity")
    total = controls.frame[total_keys].to_numpy(dtype=float)
    fiber = controls.frame[fiber_keys].to_numpy(dtype=float)
    unit = replace(optical_config, nuclear_scale=1.0)
    cont = _nuclear_amplitudes(z, log_l, cosmology, unit)
    estimate = (
        cont
        if recovery_log_l5100 is None
        else _nuclear_amplitudes(z, recovery, cosmology, unit)
    )
    line = (
        None
        if nuclear_line_flux is None
        else _line_flux_matrix(nuclear_line_flux, len(controls))
    )
    amp = cont if line is None else cont + line
    injected_fiber = fiber + unit.fiber_fraction * amp
    host4000 = _continuum_4000(fiber, z, unit)
    near_break = unit.fiber_fraction * _nuclear_4000(cont, z, unit)
    fraction = _divide(near_break, host4000 + near_break)
    dn = controls.frame.get(
        "dn4000", pd.Series(np.nan, index=controls.frame.index)
    ).to_numpy(dtype=float, na_value=np.nan)
    lo, hi = unit.dn4000_range
    diluted = np.where(
        (dn >= lo) & (dn <= hi),
        dn * (1 - fraction) + unit.nuclear_dn4000 * fraction,
        np.nan,
    )
    amp_error = 10 ** rng.normal(0.0, config.amplitude_error_dex, len(controls))
    estimate_cont = estimate * (optical_config.nuclear_scale * amp_error[:, None])
    estimate = estimate_cont if line is None else estimate_cont + line
    conv = _conversion(z, cosmology, config.w2_wavelength_micron)
    excess_w2 = 10 ** (c + log_l) * conv
    excess_w1 = (
        10**config.w1_w2_color_dex
        * excess_w2
        / (config.w2_wavelength_micron / config.w1_wavelength_micron)
    )
    pseudo = controls.assign(
        **dict(zip(total_keys, (total + amp).T, strict=True)),
        **dict(zip(fiber_keys, injected_fiber.T, strict=True)),
        dn4000=diluted,
        flux_w1=controls.column("flux_w1") + excess_w1,
        flux_w2=controls.column("flux_w2") + excess_w2,
    )
    features = _force_mask(
        _host_features(pseudo, z, unit, estimate, continuum=estimate_cont),
        config.forced_mask,
    )
    result = predict_host(
        features,
        reference,
        config=match_config,
        bands=("w1", "w2"),
        return_neighbors=False,
    ).sources
    return InjectionResult(
        result.assign(
            conv_w2=conv,
            c_true=c,
            log_l5100_ha=log_l,
            recovery_log_l5100=recovery,
            true_amplitude_r=amp[:, 1],
            injected_w2=excess_w2,
            delta_w1=result.column("excess_w1"),
            delta_w2=result.column("excess_w2"),
        )
    )


@dataclass(frozen=True, kw_only=True)
class NullConfig:
    match: MatchConfig
    proxy_features: tuple[str, ...]
    proxy_wavelength_angstrom: float
    correlation_features: tuple[str, ...]
    correlation_control: str
    max_abs_median: float
    max_abs_rank_correlation: float
    pressure_concentration: float
    pressure_max_median: float
    w1_w2_frequency_ratio: float
    color_range: tuple[float, float]
    score_threshold: float
    support_masks: tuple[int, ...]
    support_quantile: float
    n_boot: int
    interval: tuple[float, float]


@dataclass(frozen=True)
class HostNullReport:
    sources: SourceTable
    alpha: float | None
    median_f_w2: float | None
    median_f_w2_ci: tuple
    correlations: dict
    support: dict
    pressure: dict
    zero_gate: bool
    passes: bool


def _median_summary(sample, rng, config):
    values = np.sort(sample[np.isfinite(sample)])
    n = len(values)
    if not n:
        return None, (None, None)
    ci = (None, None)
    if config.n_boot:
        if n % 2:
            u = rng.beta(n // 2 + 1, n // 2 + 1, config.n_boot)
            medians = values[np.minimum((n * u).astype(int), n - 1)]
        else:
            u = rng.dirichlet([n // 2, 1, n // 2], config.n_boot).cumsum(axis=1)[:, :2]
            medians = values[np.minimum((n * u).astype(int), n - 1)].mean(axis=1)
        ci = tuple(np.quantile(medians, config.interval))
    return float(np.quantile(values, 0.5)), ci


def _pressure_color(frame, config, rng):
    paired = frame[["excess_w1", "excess_w2"]].to_numpy()
    paired = paired[np.isfinite(paired).all(axis=1)]
    n = len(paired)
    color, draws = None, []
    if n:
        w1, w2 = paired.mean(axis=0)
        if w1 > 0 and w2 > 0:
            color = float(np.log10(config.w1_w2_frequency_ratio * w1 / w2))
        for batch in range(0, config.n_boot, 128):
            indices = rng.integers(n, size=(min(128, config.n_boot - batch), n))
            means = paired[indices].mean(axis=1)
            positive = (means > 0).all(axis=1)
            draws.extend(
                np.log10(
                    config.w1_w2_frequency_ratio
                    * means[positive, 0]
                    / means[positive, 1]
                )
            )
    return {
        "n_paired": n,
        "color": color,
        "ci": tuple(np.quantile(draws, config.interval)) if draws else (None, None),
        "n_boot_positive_both": len(draws),
        "inside_color_range": (
            config.color_range[0] <= color <= config.color_range[1]
            if color is not None
            else None
        ),
    }


def _association(frame, name, control):
    columns = [name, "s_w2"] + ([control] if control else [])
    valid = np.isfinite(frame[columns]).all(axis=1)
    x, y = frame.loc[valid, [name, "s_w2"]].to_numpy().T
    rho = None
    if len(x) >= 3 and np.ptp(x) > 0 and np.ptp(y) > 0:
        if control:
            axis = rankdata(frame.loc[valid, control])
            axis -= axis.mean()
            ranked = rankdata(np.column_stack((x, y)), axis=0)
            centered = ranked - ranked.mean(axis=0)
            variance = np.dot(axis, axis)
            if variance > 0:
                residual = centered - axis[:, None] * (axis @ centered) / variance
                if (np.linalg.norm(residual, axis=0) > 1e-10).all():
                    rho = float(np.corrcoef(residual.T)[0, 1])
        else:
            rho = float(spearmanr(x, y).statistic)
    return {"rho": rho, "n": len(x)}


def assess_host_null(
    controls, reference, *, cosmology, config: NullConfig, rng
) -> HostNullReport:
    """Evaluate ordinary and high-concentration nulls plus support thresholds."""
    pred = predict_host(
        controls,
        reference,
        config=config.match,
        bands=("w1", "w2"),
        return_neighbors=False,
    ).sources
    train = reference.frame[list(config.proxy_features)].to_numpy()
    query = controls.frame[list(config.proxy_features)].to_numpy()
    rf = reference.column("flux_r")
    with np.errstate(invalid="ignore", divide="ignore"):
        target = (
            np.where(rf > 0, np.log10(rf), np.nan)
            + 2
            * np.log10(
                cosmology.luminosity_distance(reference.column("z")).to_value("cm")
            )
            + np.log10(
                4
                * np.pi
                * AB_NMGY_CGS
                * C_ANGSTROM_S
                / config.proxy_wavelength_angstrom
            )
        )
    good = np.isfinite(train).all(axis=1) & np.isfinite(target)
    center, scale = train[good].mean(axis=0), train[good].std(axis=0)
    if not (np.isfinite(scale) & (scale > 0)).all():
        raise ContractError(
            "Reference pool cannot support the optical luminosity proxy"
        )
    coef = np.linalg.lstsq(
        np.column_stack((np.ones(good.sum()), (train[good] - center) / scale)),
        target[good],
        rcond=None,
    )[0]
    proxy = np.full(len(query), np.nan)
    good = np.isfinite(query).all(axis=1)
    proxy[good] = coef[0] + ((query[good] - center) / scale) @ coef[1:]
    sources = pred.assign(optical_luminosity_proxy=proxy)
    associations = {
        name: _association(sources.frame, name, None)
        for name in ("optical_luminosity_proxy", *config.correlation_features)
    }
    associations["optical_proxy_partial"] = _association(
        sources.frame, "optical_luminosity_proxy", config.correlation_control
    )
    valid = np.isfinite(sources.column("s_w2"))
    sample = sources.column("f_w2")
    median, ci = _median_summary(sample[valid], rng, config)
    gate = (
        median is not None
        and abs(median) <= config.max_abs_median
        and all(
            item["rho"] is not None
            and abs(item["rho"]) < config.max_abs_rank_correlation
            for item in associations.values()
        )
    )
    pressure = valid & (
        sources.column("observed_concentration_r") > config.pressure_concentration
    )
    pressure_median, pressure_ci = _median_summary(sample[pressure], rng, config)
    color = _pressure_color(sources.frame.loc[pressure], config, rng)
    support = {}
    for mask in config.support_masks:
        excluded = {coord for bit, coord, _ in MASKED_FEATURES if mask & bit}
        kept = tuple(key for key in config.match.features if key not in excluded)
        use = np.isfinite(controls.frame[list(kept)]).all(axis=1)
        located = predict_host(
            SourceTable(controls.frame.loc[use]),
            reference,
            config=replace(config.match, features=kept),
            bands=(),
            return_neighbors=False,
        ).sources
        distance = located.column("distance_k")
        distance = distance[np.isfinite(distance)]
        support[mask] = {
            "n": len(distance),
            "threshold": float(np.quantile(distance, config.support_quantile))
            if len(distance)
            else None,
        }
    alpha = (
        float((sources.column("s_w2")[valid] >= config.score_threshold).mean())
        if valid.any()
        else None
    )
    return HostNullReport(
        sources,
        alpha,
        median,
        ci,
        associations,
        support,
        {
            "n": int(pressure.sum()),
            "median_f_w2": pressure_median,
            "median_f_w2_ci": pressure_ci,
            "color": color,
        },
        gate,
        gate
        and pressure_median is not None
        and pressure_median <= config.pressure_max_median,
    )


@dataclass(frozen=True, kw_only=True)
class RecoveryConfig:
    layer: str
    fit: FitConfig
    profile: ProfileConfig
    base_mu: float
    nominal_log_l5100: float | None
    mu_offsets: tuple[float, ...]
    sigmas: tuple[float, ...]
    zero_lum_seed: int
    zero_optical_seed: int
    optical_seed_offset: int
    lum_seed_offset: int
    max_lr: float
    upper_margin: float
    max_abs_mu_bias: float
    max_abs_sigma_bias: float


def check_recovery(
    heldout,
    reference,
    kernels,
    *,
    luminosities,
    cosmology,
    optical_config,
    match_config,
    injection_config,
    config: RecoveryConfig,
    seeds,
):
    """Evaluate thermal zero and an injection grid on a preselected held-out pool."""
    _check_role(heldout, "heldout")
    _check_role(reference, "reference")
    if (
        not len(seeds)
        or not config.mu_offsets
        or not all(sd > 0 for sd in config.sigmas)
        or not config.sigmas
    ):
        raise ContractError("Recovery requires a nonempty grid and seed sequence")
    n = len(heldout)
    layer = np.full(n, config.layer)
    fit_config = config.fit

    def mock(log_l, seed):
        return inject_nuclei(
            heldout,
            reference,
            log_l5100=log_l,
            c_true=-np.inf,
            recovery_log_l5100=None,
            cosmology=cosmology,
            optical_config=optical_config,
            match_config=match_config,
            config=injection_config,
            rng=np.random.default_rng(seed),
        ).sources.assign(kernel_layer=layer, fit_group=layer)

    log_l = np.random.default_rng(config.zero_lum_seed).choice(
        luminosities, n, replace=True
    )
    zero = mock(log_l, config.zero_optical_seed)
    ctx = _context(zero, kernels, fit_config.grid)
    best = _fit(ctx, fit_config, profile=config.profile)
    null_nll = float(-ctx.log_zero.sum())
    lr = float(2 * (null_nll - best.nll))
    upper, _ = _mu_profile(ctx, best, fit_config, config.profile)
    zero_result = {
        "fit": best,
        "n": int(ctx.ok.sum()),
        "null_nll": null_nll,
        "lr": lr,
        "mu_upper95": upper,
        "pass_lr": abs(lr) < config.max_lr,
        "pass_mu_upper95": upper is not None
        and upper < config.base_mu - config.upper_margin,
    }
    mocks = {}
    for seed in seeds:
        log_l = config.nominal_log_l5100
        if log_l is None:
            log_l = np.random.default_rng(seed + config.lum_seed_offset).choice(
                luminosities, n, replace=True
            )
        mocks[seed] = mock(log_l, seed + config.optical_seed_offset)

    cells = {}
    for offset in config.mu_offsets:
        mu0 = config.base_mu + offset
        for sd in config.sigmas:
            records = []
            for seed, sources in mocks.items():
                truth = mu0 + sd * np.random.default_rng(seed).normal(size=n)
                obs = sources.column("delta_w2") + 10.0 ** (
                    truth + sources.column("log_l5100_ha")
                ) * sources.column("conv_w2")
                ctx = _context(sources.assign(delta_w2=obs), kernels, fit_config.grid)
                fit = _fit(ctx, fit_config)
                records.append(
                    {
                        "seed": seed,
                        "fit": fit,
                        "n": int(ctx.ok.sum()),
                        "mu_bias": fit.mu - mu0,
                        "sigma_bias": fit.sigma - sd,
                    }
                )
            mu_bias = float(np.mean([row["mu_bias"] for row in records]))
            sd_bias = float(np.mean([row["sigma_bias"] for row in records]))
            cells[offset, sd] = {
                "mu_bias_mean": mu_bias,
                "sigma_bias_mean": sd_bias,
                "seeds": records,
                "passes": abs(mu_bias) <= config.max_abs_mu_bias
                and abs(sd_bias) <= config.max_abs_sigma_bias,
            }
    return {
        "zero": zero_result,
        "cells": cells,
        "passes": zero_result["pass_lr"]
        and zero_result["pass_mu_upper95"]
        and all(cell["passes"] for cell in cells.values()),
    }


@dataclass(frozen=True, kw_only=True)
class BalanceConfig:
    """Bin-balance metrics, bootstrap settings, and optional comparison pairs."""

    median_keys: tuple[str, ...]
    rate_keys: tuple[str, ...]
    log_median_keys: tuple[str, ...]
    detected_mask_key: str | None
    n_boot: int
    interval: tuple[float, float]
    compare_pairs: tuple[tuple[str, str], ...]

    def __post_init__(self):
        if self.n_boot < 0:
            raise ContractError(f"n_boot must be >= 0, got {self.n_boot}")
        lo, hi = self.interval
        if not (0.0 <= lo < hi <= 1.0):
            raise ContractError(f"Invalid bootstrap interval {self.interval}")
        if not (self.median_keys or self.rate_keys or self.log_median_keys):
            raise ContractError("At least one balance metric key is required")


@dataclass(frozen=True)
class BalanceReport:
    """Per-bin balance distributions, top-minus-bottom diffs, and shift tables."""

    by_bin_key: dict[str, dict]
    comparisons: dict[tuple[str, str], dict]


def _boot_single(values, stat_fn, rng, n_boot, interval):
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n == 0:
        return {"n": 0, "value": None, "ci": [None, None]}
    pt = float(stat_fn(x))
    if n_boot == 0:
        return {"n": n, "value": pt, "ci": [None, None]}
    idx = rng.integers(0, n, size=(n_boot, n))
    draws = np.array([stat_fn(x[idx[k]]) for k in range(n_boot)], dtype=float)
    lo, hi = np.quantile(draws, interval)
    return {"n": n, "value": pt, "ci": [float(lo), float(hi)]}


def _boot_diff(a, b, stat_fn, rng, n_boot, interval):
    xa = np.asarray(a, dtype=float)
    xb = np.asarray(b, dtype=float)
    xa = xa[np.isfinite(xa)]
    xb = xb[np.isfinite(xb)]
    na, nb = len(xa), len(xb)
    if na == 0 or nb == 0:
        return {"diff": None, "ci": [None, None], "sd": None, "z": None}
    pt = float(stat_fn(xb) - stat_fn(xa))
    if n_boot == 0:
        return {"diff": pt, "ci": [None, None], "sd": None, "z": None}
    ia = rng.integers(0, na, size=(n_boot, na))
    ib = rng.integers(0, nb, size=(n_boot, nb))
    draws = np.array(
        [stat_fn(xb[ib[k]]) - stat_fn(xa[ia[k]]) for k in range(n_boot)], dtype=float
    )
    lo, hi = np.quantile(draws, interval)
    sd = float(np.std(draws, ddof=1))
    z = float(pt / sd) if sd > 0 else None
    return {"diff": pt, "ci": [float(lo), float(hi)], "sd": sd, "z": z}


def compare_bin_assignments(
    table_a: SourceTable,
    table_b: SourceTable,
    *,
    key_a: str,
    key_b: str,
) -> dict:
    """Compare two integer bin assignments aligned by canonical ``source_id``."""
    _require(table_a, (key_a,), context="bin-comparison")
    _require(table_b, (key_b,), context="bin-comparison")
    joined = pd.merge(
        table_a.frame[["source_id", key_a]].rename(columns={key_a: "_a"}),
        table_b.frame[["source_id", key_b]].rename(columns={key_b: "_b"}),
        on="source_id",
        how="inner",
        validate="1:1",
    )
    valid = joined["_a"].notna() & joined["_b"].notna()
    a = joined.loc[valid, "_a"].to_numpy(dtype=np.int64)
    b = joined.loc[valid, "_b"].to_numpy(dtype=np.int64)
    n = len(a)
    if n == 0:
        return {
            "n": 0,
            "same_fraction": None,
            "changed_fraction": None,
            "move1_fraction": None,
            "jump2_plus_fraction": None,
            "labels": [],
            "confusion": [],
        }
    labels = sorted(set(a.tolist()) | set(b.tolist()))
    diff = np.abs(a - b)
    confusion = [[int(np.sum((a == i) & (b == j))) for j in labels] for i in labels]
    return {
        "n": int(n),
        "same_fraction": float(np.mean(diff == 0)),
        "changed_fraction": float(np.mean(diff > 0)),
        "move1_fraction": float(np.mean(diff == 1)),
        "jump2_plus_fraction": float(np.mean(diff >= 2)),
        "labels": [int(x) for x in labels],
        "confusion": confusion,
    }


def assess_balance(
    sources: SourceTable,
    *,
    bin_keys: tuple[str, ...],
    config: BalanceConfig,
    rng: np.random.Generator | None,
) -> BalanceReport:
    """Evaluate per-bin balance, top-minus-bottom diffs, and shift matrices."""
    if not bin_keys:
        raise ContractError("bin_keys must be nonempty")
    if config.n_boot > 0 and rng is None:
        raise ContractError("rng is required when n_boot > 0")
    needed = {
        *bin_keys,
        *config.median_keys,
        *config.rate_keys,
        *config.log_median_keys,
    }
    if config.detected_mask_key is not None:
        needed.add(config.detected_mask_key)
    for k_a, k_b in config.compare_pairs:
        needed.add(k_a)
        needed.add(k_b)
    _require(sources, needed, context="balance")

    frame = sources.frame
    det_all = (
        frame[config.detected_mask_key].to_numpy(dtype=bool)
        if config.detected_mask_key is not None
        else np.ones(len(frame), dtype=bool)
    )

    by_bin_key: dict[str, dict] = {}
    for bin_key in bin_keys:
        bcol = frame[bin_key]
        valid_b = bcol.notna().to_numpy(dtype=bool)
        bvals = bcol.loc[valid_b].to_numpy(dtype=np.int64)
        labels = sorted(set(bvals.tolist()))
        if len(labels) < 2:
            raise ContractError(
                f"{bin_key!r} needs at least two occupied bins for balance checks"
            )
        sub_frame = frame.loc[valid_b]
        sub_det = det_all[valid_b]

        per_bin: dict[str, dict] = {}
        for label in labels:
            bm = bvals == label
            g = sub_frame.loc[bm]
            g_det = sub_det[bm]
            entry: dict[str, object] = {
                "n": int(bm.sum()),
                "rates": {},
                "log_medians": {},
                "medians": {},
            }
            for rk in config.rate_keys:
                entry["rates"][rk] = _boot_single(
                    g[rk].to_numpy(dtype=float),
                    np.mean,
                    rng,
                    config.n_boot,
                    config.interval,
                )
            for lk in config.log_median_keys:
                arr = g[lk].to_numpy(dtype=float, na_value=np.nan)[g_det]
                arr = arr[np.isfinite(arr) & (arr > 0)]
                entry["log_medians"][lk] = {
                    "linear": _boot_single(
                        arr, np.median, rng, config.n_boot, config.interval
                    ),
                    "log10": _boot_single(
                        np.log10(arr), np.median, rng, config.n_boot, config.interval
                    ),
                }
            for mk in config.median_keys:
                entry["medians"][mk] = _boot_single(
                    g[mk].to_numpy(dtype=float, na_value=np.nan),
                    np.median,
                    rng,
                    config.n_boot,
                    config.interval,
                )
            per_bin[str(label)] = entry

        m_lo = bvals == labels[0]
        m_hi = bvals == labels[-1]
        g_lo = sub_frame.loc[m_lo]
        g_hi = sub_frame.loc[m_hi]
        det_lo = sub_det[m_lo]
        det_hi = sub_det[m_hi]

        diffs: dict[str, object] = {"log_medians": {}, "rates": {}, "medians": {}}
        for lk in config.log_median_keys:
            a = g_lo[lk].to_numpy(dtype=float, na_value=np.nan)[det_lo]
            b = g_hi[lk].to_numpy(dtype=float, na_value=np.nan)[det_hi]
            a = a[np.isfinite(a) & (a > 0)]
            b = b[np.isfinite(b) & (b > 0)]
            diffs["log_medians"][lk] = {
                "log10_median": _boot_diff(
                    a,
                    b,
                    lambda v: float(np.log10(np.median(v))),
                    rng,
                    config.n_boot,
                    config.interval,
                ),
                "median_log10": _boot_diff(
                    np.log10(a),
                    np.log10(b),
                    np.median,
                    rng,
                    config.n_boot,
                    config.interval,
                ),
                "linear_median": _boot_diff(
                    a, b, np.median, rng, config.n_boot, config.interval
                ),
            }
        for rk in config.rate_keys:
            diffs["rates"][rk] = _boot_diff(
                g_lo[rk].to_numpy(dtype=float),
                g_hi[rk].to_numpy(dtype=float),
                np.mean,
                rng,
                config.n_boot,
                config.interval,
            )
        for mk in config.median_keys:
            diffs["medians"][mk] = _boot_diff(
                g_lo[mk].to_numpy(dtype=float, na_value=np.nan),
                g_hi[mk].to_numpy(dtype=float, na_value=np.nan),
                np.median,
                rng,
                config.n_boot,
                config.interval,
            )

        by_bin_key[bin_key] = {
            "n_bins": len(labels),
            "labels": labels,
            "per_bin": per_bin,
            "top_minus_bottom": diffs,
        }

    comparisons = {
        (k_a, k_b): compare_bin_assignments(sources, sources, key_a=k_a, key_b=k_b)
        for k_a, k_b in config.compare_pairs
    }
    return BalanceReport(by_bin_key=by_bin_key, comparisons=comparisons)


@dataclass(frozen=True, kw_only=True)
class PPCConfig:
    """Posterior-predictive truth modes, binning, and optional residualization."""

    truth_modes: tuple[tuple[str, str, float], ...]
    cell_key: str
    n_fine: int
    merge_factor: int
    residual_covariate_keys: tuple[str, ...] | None
    residual_add_intercept: bool
    quantiles: tuple[float, float]
    return_seeds: bool

    def __post_init__(self):
        if not self.truth_modes:
            raise ContractError("truth_modes must be nonempty")
        seen: set[str] = set()
        for label, mode, scatter in self.truth_modes:
            if not label or label in seen:
                raise ContractError(f"Invalid or duplicate truth mode label {label!r}")
            seen.add(label)
            if mode not in ("none", "additive", "variance_conserving"):
                raise ContractError(f"Unknown PPC truth mode {mode!r}")
            if not (np.isfinite(scatter) and scatter >= 0.0):
                raise ContractError(f"Invalid EW scatter {scatter}")
            if mode == "none" and scatter != 0.0:
                raise ContractError("Truth mode 'none' requires scatter == 0.0")
        if (
            self.n_fine < 2
            or self.merge_factor < 1
            or (self.n_fine % self.merge_factor) != 0
        ):
            raise ContractError(
                f"n_fine ({self.n_fine}) must be >= 2 and divisible by "
                f"merge_factor ({self.merge_factor})"
            )
        lo, hi = self.quantiles
        if not (0.0 <= lo < hi <= 1.0):
            raise ContractError(f"Invalid summary quantiles {self.quantiles}")


@dataclass(frozen=True)
class PPCReport:
    """Posterior-predictive summaries per fit group and across merged groups."""

    groups: dict[str, dict[str, dict]]
    merged: dict[str, dict] | None


def make_ppc_seeds(
    groups: tuple[str, ...],
    truth_labels: tuple[str, ...],
    *,
    base_seed: int,
    n_seeds: int,
    group_stride: int,
    mode_stride: int,
) -> dict[tuple[str, str], tuple[int, ...]]:
    """Construct explicit per-(group, truth_mode) PPC seed schedules."""
    if n_seeds < 1:
        raise ContractError(f"n_seeds must be >= 1, got {n_seeds}")
    out: dict[tuple[str, str], tuple[int, ...]] = {}
    for g_idx, g_label in enumerate(groups, start=1):
        for m_idx, m_label in enumerate(truth_labels, start=1):
            offset = base_seed + group_stride * g_idx + mode_stride * m_idx
            out[g_label, m_label] = tuple(offset + k for k in range(n_seeds))
    return out


def _sample_mixture_residuals(sublayers, masks, kernels, rng):
    s = np.empty(len(masks), dtype=float)
    for lay in np.unique(sublayers):
        sel_l = sublayers == lay
        for mode in np.unique(masks[sel_l]):
            sel = sel_l & (masks == mode)
            pars = np.asarray(kernels.parameters(str(lay), int(mode)), dtype=float)
            w = pars[:, 0] / pars[:, 0].sum()
            idx = rng.choice(len(pars), size=int(sel.sum()), p=w)
            picked = pars[idx]
            s[sel] = picked[:, 1] + picked[:, 2] * rng.standard_t(picked[:, 3])
    return s


def _cell_bin_zero_based(table, cell_values, values, n_bins):
    work = table.assign(_ppc_val=values)
    out = np.empty(len(values), dtype=int)
    for c_label in pd.unique(cell_values):
        mask = cell_values == c_label
        b0 = bin_equal_n(work, mask=mask, key="_ppc_val", n_bins=n_bins)
        out[mask] = b0[mask]
    return out


def _eval_ppc_bins(c_hat, c_true, pred, true, n_bins):
    means_true = [float(c_true[pred == b].mean()) for b in range(n_bins)]
    means_est = [float(c_hat[pred == b].mean()) for b in range(n_bins)]
    means_oracle = [float(c_true[true == b].mean()) for b in range(n_bins)]
    span = means_true[-1] - means_true[0]
    same = float(np.mean(true == pred))
    within1 = float(np.mean(np.abs(true - pred) <= 1))
    est_span = means_est[-1] - means_est[0]
    oracle_span = means_oracle[-1] - means_oracle[0]
    return {
        "same_bin": same,
        "within_one_bin": within1,
        "jump2_plus": float(1.0 - within1),
        "calibration_ratio": float(span / est_span) if est_span != 0 else np.nan,
        "span_retention": float(span / oracle_span) if oracle_span != 0 else np.nan,
    }


def _summarize_ppc_records(records, keys, quantiles):
    q_lo, q_hi = quantiles
    summary = {}
    for k in keys:
        vals = np.array([r[k] for r in records], dtype=float)
        lo, med, hi = np.quantile(vals, [q_lo, 0.50, q_hi])
        summary[k] = {
            "median": float(med),
            "q_low": float(lo),
            "q_high": float(hi),
            "mean": float(vals.mean()),
            "sd": float(vals.std(ddof=1)) if len(vals) > 1 else 0.0,
        }
    return summary


def posterior_predictive(
    inputs: SourceTable,
    kernels,
    fit,
    cells: SourceTable,
    *,
    fit_config: FitConfig,
    ppc_config: PPCConfig,
    seeds: dict[tuple[str, str], tuple[int, ...]],
) -> PPCReport:
    """Evaluate bin purity, calibration, and span retention via real-noise PPC.

    Each seed simulates true ratios, optional EW scatter, and mixture-kernel
    residuals, refits the population model, optionally projects both truth and
    posterior onto the same OLS covariate complement, and compares equal-n bins
    within the supplied cells.
    """
    req = [
        "fit_group",
        "kernel_layer",
        "match_mask",
        "sigma_tot_w2",
        "conv_w2",
        "log_l5100_ha",
    ]
    if ppc_config.residual_covariate_keys is not None:
        req.extend(ppc_config.residual_covariate_keys)
    _require(inputs, req, context="posterior-predictive")
    _require(cells, (ppc_config.cell_key,), context="posterior-predictive cell")

    aligned_cells = cells.reorder_to(inputs.id_strings())
    cell_col = aligned_cells.column(ppc_config.cell_key)
    groups_map = fit.groups if isinstance(fit, PopulationFit) else fit

    fit_labels = inputs.column("fit_group")
    if any(not isinstance(g, str) or not g for g in fit_labels):
        raise ContractError("fit_group must contain nonempty strings")
    group_order = list(dict.fromkeys(fit_labels))

    sim_fit_config = replace(fit_config, n_boot=0)
    n_fine = ppc_config.n_fine
    merge_factor = ppc_config.merge_factor
    n_coarse = n_fine // merge_factor

    # Pre-validate and slice eligible rows per group
    group_data: dict[str, dict] = {}
    for g_label in group_order:
        prior = groups_map.get(g_label)
        if prior is None or prior.mu is None or prior.sigma is None:
            raise ContractError(f"Missing valid fitted prior for group {g_label!r}")
        gmask = fit_labels == g_label
        sub = SourceTable(inputs.frame.loc[gmask])
        sub_cells = cell_col[gmask]
        sigma = sub.frame["sigma_tot_w2"].to_numpy(dtype=float, na_value=np.nan)
        conv = sub.frame["conv_w2"].to_numpy(dtype=float, na_value=np.nan)
        logl = sub.frame["log_l5100_ha"].to_numpy(dtype=float, na_value=np.nan)
        modes = pd.to_numeric(sub.frame["match_mask"], errors="coerce").to_numpy(
            dtype=float, na_value=np.nan
        )
        ok = (
            np.isfinite(sigma)
            & (sigma > 0)
            & np.isfinite(conv)
            & (conv > 0)
            & np.isfinite(logl)
            & np.isin(modes, (0, 1, 2, 3))
            & np.array([isinstance(c, str) and bool(c) for c in sub_cells], dtype=bool)
        )
        if not ok.any():
            raise ContractError(f"No eligible PPC sources in group {g_label!r}")
        ok_sub = SourceTable(sub.frame.loc[ok])
        ok_cells = np.asarray(sub_cells[ok], dtype=object)

        Q = None
        if ppc_config.residual_covariate_keys is not None:
            cov_cols = [
                ok_sub.frame[k].to_numpy(dtype=float, na_value=np.nan)
                for k in ppc_config.residual_covariate_keys
            ]
            if not all(np.isfinite(c).all() for c in cov_cols):
                raise ContractError(
                    f"Non-finite PPC residual covariates in group {g_label!r}"
                )
            if ppc_config.residual_add_intercept:
                cov_cols.append(np.ones(len(ok_sub), dtype=float))
            X = np.column_stack(cov_cols)
            if np.linalg.matrix_rank(X) < X.shape[1]:
                raise ContractError(
                    f"Rank-deficient PPC residual covariate matrix in group {g_label!r}"
                )
            Q, _ = np.linalg.qr(X, mode="reduced")

        group_data[g_label] = {
            "prior": prior,
            "table": ok_sub,
            "cells": ok_cells,
            "sublayers": ok_sub.column("kernel_layer").astype(str),
            "logl": ok_sub.frame["log_l5100_ha"].to_numpy(dtype=float),
            "conv": ok_sub.frame["conv_w2"].to_numpy(dtype=float),
            "sigma": ok_sub.frame["sigma_tot_w2"].to_numpy(dtype=float),
            "masks": ok_sub.frame["match_mask"].to_numpy(dtype=int),
            "Q": Q,
        }

    group_out: dict[str, dict[str, dict]] = {g: {} for g in group_order}
    merged_out: dict[str, dict] | None = {} if len(group_order) > 1 else None

    for t_label, t_mode, ew_scatter in ppc_config.truth_modes:
        seed_lists: dict[str, tuple[int, ...]] = {}
        for g_label in group_order:
            key = (g_label, t_label)
            if key not in seeds or len(seeds[key]) == 0:
                raise ContractError(f"Missing PPC seeds for {key!r}")
            seed_lists[g_label] = tuple(int(s) for s in seeds[key])
        n_seeds_set = {len(v) for v in seed_lists.values()}
        if len(n_seeds_set) != 1:
            raise ContractError(
                f"All fit groups must supply equal seed counts for mode {t_label!r}"
            )
        n_seeds = next(iter(n_seeds_set))

        per_group_recs: dict[str, list[dict]] = {g: [] for g in group_order}
        merged_recs: list[dict] = []

        for k in range(n_seeds):
            m_ch, m_ct, m_ch_c, m_ct_c = [], [], [], []
            m_lam, m_csd = [], []
            m_pf, m_tf, m_pc, m_tc = [], [], [], []

            for g_label in group_order:
                gd = group_data[g_label]
                prior = gd["prior"]
                n = len(gd["logl"])
                if t_mode == "none":
                    sigma_cont, ew_sd = prior.sigma, 0.0
                elif t_mode == "additive":
                    sigma_cont, ew_sd = prior.sigma, ew_scatter
                else:
                    if prior.sigma <= ew_scatter:
                        raise ContractError(
                            f"Group {g_label!r} sigma ({prior.sigma}) "
                            f"<= ew_scatter ({ew_scatter})"
                        )
                    sigma_cont = float(np.sqrt(prior.sigma**2 - ew_scatter**2))
                    ew_sd = ew_scatter

                seed_val = seed_lists[g_label][k]
                rng = np.random.default_rng(seed_val)
                c_cont = rng.normal(prior.mu, sigma_cont, size=n)
                if ew_sd > 0:
                    eps = rng.normal(0.0, ew_sd, size=n)
                    logl_true = gd["logl"] - eps
                else:
                    logl_true = gd["logl"]

                s_noise = _sample_mixture_residuals(
                    gd["sublayers"], gd["masks"], kernels, rng
                )
                delta_sim = (
                    10.0 ** (c_cont + logl_true) * gd["conv"] + gd["sigma"] * s_noise
                )
                sim_table = gd["table"].assign(delta_w2=delta_sim)
                ctx = _context(sim_table, kernels, sim_fit_config.grid)
                sim_fit = _fit(ctx, sim_fit_config)
                chat, csd, lam = _posterior_stats(ctx, sim_fit)

                Q = gd["Q"]
                if Q is not None:
                    ch_eval = chat - Q @ (Q.T @ chat)
                    ct_eval = c_cont - Q @ (Q.T @ c_cont)
                else:
                    ch_eval = chat
                    ct_eval = c_cont

                pf = _cell_bin_zero_based(gd["table"], gd["cells"], ch_eval, n_fine)
                tf = _cell_bin_zero_based(gd["table"], gd["cells"], ct_eval, n_fine)
                pc, tc = pf // merge_factor, tf // merge_factor

                bc = _eval_ppc_bins(ch_eval, ct_eval, pc, tc, n_coarse)
                bf = _eval_ppc_bins(ch_eval, ct_eval, pf, tf, n_fine)
                per_group_recs[g_label].append(
                    {
                        "seed": seed_val,
                        "rho": float(spearmanr(ch_eval, ct_eval).statistic),
                        "lambda_median": float(np.median(lam)),
                        "c_sd_median": float(np.median(csd)),
                        "coarse_same_bin": bc["same_bin"],
                        "coarse_within_one_bin": bc["within_one_bin"],
                        "coarse_jump2_plus": bc["jump2_plus"],
                        "coarse_calibration_ratio": bc["calibration_ratio"],
                        "coarse_span_retention": bc["span_retention"],
                        "fine_same_bin": bf["same_bin"],
                        "fine_within_one_bin": bf["within_one_bin"],
                        "fine_jump2_plus": bf["jump2_plus"],
                        "fine_calibration_ratio": bf["calibration_ratio"],
                        "fine_span_retention": bf["span_retention"],
                    }
                )

                if merged_out is not None:
                    m_ch.append(ch_eval)
                    m_ct.append(ct_eval)
                    m_ch_c.append(ch_eval - ch_eval.mean())
                    m_ct_c.append(ct_eval - ct_eval.mean())
                    m_lam.append(lam)
                    m_csd.append(csd)
                    m_pf.append(pf)
                    m_tf.append(tf)
                    m_pc.append(pc)
                    m_tc.append(tc)

            if merged_out is not None:
                ch_all = np.concatenate(m_ch)
                ct_all = np.concatenate(m_ct)
                ch_c = np.concatenate(m_ch_c)
                ct_c = np.concatenate(m_ct_c)
                bc_m = _eval_ppc_bins(
                    ch_all, ct_all, np.concatenate(m_pc), np.concatenate(m_tc), n_coarse
                )
                bf_m = _eval_ppc_bins(
                    ch_all, ct_all, np.concatenate(m_pf), np.concatenate(m_tf), n_fine
                )
                merged_recs.append(
                    {
                        "seed_idx": int(k),
                        "rho_pooled": float(spearmanr(ch_all, ct_all).statistic),
                        "rho_within_group": float(spearmanr(ch_c, ct_c).statistic),
                        "lambda_median": float(np.median(np.concatenate(m_lam))),
                        "c_sd_median": float(np.median(np.concatenate(m_csd))),
                        "coarse_same_bin": bc_m["same_bin"],
                        "coarse_within_one_bin": bc_m["within_one_bin"],
                        "coarse_jump2_plus": bc_m["jump2_plus"],
                        "coarse_calibration_ratio": bc_m["calibration_ratio"],
                        "coarse_span_retention": bc_m["span_retention"],
                        "fine_same_bin": bf_m["same_bin"],
                        "fine_within_one_bin": bf_m["within_one_bin"],
                        "fine_jump2_plus": bf_m["jump2_plus"],
                        "fine_calibration_ratio": bf_m["calibration_ratio"],
                        "fine_span_retention": bf_m["span_retention"],
                    }
                )

        for g_label in group_order:
            recs = per_group_recs[g_label]
            keys = [k for k in recs[0] if k != "seed"]
            entry: dict[str, object] = {
                "truth_mode": t_mode,
                "ew_scatter": float(ew_scatter),
                "n_seeds": n_seeds,
                "summary": _summarize_ppc_records(recs, keys, ppc_config.quantiles),
            }
            if ppc_config.return_seeds:
                entry["seeds"] = recs
            group_out[g_label][t_label] = entry

        if merged_out is not None:
            keys_m = [k for k in merged_recs[0] if k != "seed_idx"]
            m_entry: dict[str, object] = {
                "truth_mode": t_mode,
                "ew_scatter": float(ew_scatter),
                "n_seeds": n_seeds,
                "summary": _summarize_ppc_records(
                    merged_recs, keys_m, ppc_config.quantiles
                ),
            }
            if ppc_config.return_seeds:
                m_entry["seeds"] = merged_recs
            merged_out[t_label] = m_entry

    return PPCReport(groups=group_out, merged=merged_out)
