"""Optical pairing, nuclear injection, and independent W2 validation."""

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

from qsokit.constants import AB_NMGY_CGS, C_ANGSTROM_S
from qsokit.errors import ContractError
from qsokit.table import SourceTable

from .model import FitConfig, ProfileConfig, _context, _fit, _mu_profile
from .twins import (
    MASKED_FEATURES,
    OPTICAL_BANDS,
    MatchConfig,
    OpticalConfig,
    _continuum_4000,
    _divide,
    _host_features,
    _nearest,
    _nuclear_4000,
    _nuclear_amplitudes,
    _redshift,
    _require,
    predict_host,
)


def _check_role(sources, expected):
    _require(sources, ("role",))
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
    _require(targets, (*coords, "kernel_layer"))
    _require(controls, coords)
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
    _require(targets, ("match_mask",))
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
) -> InjectionResult:
    """Inject optical nuclei, perturb the optical recovery, and predict excesses.

    Input scalars broadcast over controls. Arrays must follow control row
    order. Setting c_true to negative infinity gives exactly zero thermal flux.
    """
    z = _redshift(controls)
    total_keys = [f"flux_{band}" for band in OPTICAL_BANDS]
    fiber_keys = [f"fiber_flux_{band}" for band in OPTICAL_BANDS]
    _require(controls, [*total_keys, *fiber_keys, "flux_w1", "flux_w2"])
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
    amp = _nuclear_amplitudes(z, log_l, cosmology, unit)
    estimate = (
        amp
        if recovery_log_l5100 is None
        else _nuclear_amplitudes(z, recovery, cosmology, unit)
    )
    injected_fiber = fiber + unit.fiber_fraction * amp
    host4000 = _continuum_4000(fiber, z, unit)
    near_break = unit.fiber_fraction * _nuclear_4000(amp, z, unit)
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
    estimate = estimate * (optical_config.nuclear_scale * amp_error[:, None])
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
        _host_features(pseudo, z, unit, estimate), config.forced_mask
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
