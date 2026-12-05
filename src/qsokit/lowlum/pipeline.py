"""End-to-end in-memory orchestration for low-luminosity AGN W2 excess ratios."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from astropy.cosmology import Cosmology

from qsokit.constants import AB_NMGY_CGS, C_ANGSTROM_S
from qsokit.errors import ContractError
from qsokit.table import SourceTable

from . import bins, calibration, kernels, model, twins, validate
from .twins import _require


@dataclass(frozen=True, kw_only=True)
class RunConfig:
    """Explicit configuration for the full in-memory W2 excess-ratio pipeline."""

    cosmology: Cosmology
    photometry_convention: str
    luminosity_calibration: Literal["gh05_ha"] | None
    mass_calibration: Literal["gh05_ha_virial"] | None
    optical: twins.OpticalConfig
    match: twins.MatchConfig
    bands: tuple[str, ...]
    w2_wavelength_micron: float
    fit: model.FitConfig
    cells: bins.CellConfig | None
    ols: bins.OLSConfig | None
    ols_value_key: str
    ols_covariate_keys: tuple[str, ...]
    ols_group_key: str | None
    redshift_covariate_key: str | None
    bin_value_key: str
    bin_cell_key: str
    bin_group_key: str | None
    n_fine: int
    merge_factor: int
    # Optional pipeline components and explicit inputs / seeds
    fit_selection_key: str | None
    kernels: kernels.KernelSet | None
    pair: validate.PairConfig | None
    pairs: pd.DataFrame | None
    injection: validate.InjectionConfig | None
    kernel_config: kernels.KernelConfig | None
    null: validate.NullConfig | None
    null_roles: tuple[str, ...]
    recovery: tuple[tuple[validate.RecoveryConfig, tuple[int, ...]], ...]
    linear: model.LinearConfig | None
    balance: validate.BalanceConfig | None
    balance_bin_keys: tuple[str, ...]
    ppc: validate.PPCConfig | None
    ppc_seeds: dict[tuple[str, str], tuple[int, ...]] | None
    # Explicit independent seeds
    pair_seed: int | None
    kernel_seed: int | None
    null_seed: int | None
    fit_seed: int
    linear_seed: int | None
    ols_seed: int | None
    balance_seed: int | None

    def __post_init__(self) -> None:
        if not self.photometry_convention:
            raise ContractError("photometry_convention must be nonempty")
        if "w2" not in self.bands:
            raise ContractError("bands must include 'w2'")
        if not (
            np.isfinite(self.w2_wavelength_micron) and self.w2_wavelength_micron > 0
        ):
            raise ContractError("w2_wavelength_micron must be finite and positive")
        if (self.luminosity_calibration is None) != (self.mass_calibration is None):
            raise ContractError(
                "luminosity_calibration and mass_calibration must both be set or None"
            )
        if self.kernels is None:
            if self.injection is None or self.kernel_config is None:
                raise ContractError(
                    "Supply either prebuilt kernels or both injection and kernel_config"
                )
            if self.pairs is None and self.pair is None:
                raise ContractError(
                    "Building kernels requires pair config or a prebuilt pairs table"
                )
            if self.kernel_seed is None:
                raise ContractError("kernel_seed is required when building kernels")
            if self.pairs is None and self.pair_seed is None:
                raise ContractError("pair_seed is required when pairing controls")
        if self.null is not None and (not self.null_roles or self.null_seed is None):
            raise ContractError(
                "null validation requires nonempty null_roles and null_seed"
            )
        if self.recovery and self.injection is None:
            raise ContractError("recovery validation requires injection config")
        if self.linear is not None and self.linear_seed is None:
            raise ContractError("linear_seed is required when linear config is set")
        if self.ols is not None and self.ols.n_boot > 0 and self.ols_seed is None:
            raise ContractError("ols_seed is required when ols.n_boot > 0")
        if self.balance is not None:
            if not self.balance_bin_keys:
                raise ContractError("balance requires nonempty balance_bin_keys")
            if self.balance.n_boot > 0 and self.balance_seed is None:
                raise ContractError("balance_seed is required when balance.n_boot > 0")
        if self.ppc is not None and self.ppc_seeds is None:
            raise ContractError("ppc_seeds is required when ppc config is set")


@dataclass(frozen=True)
class RunResult:
    """In-memory outputs from all stages of :func:`run`."""

    agn_features: SourceTable
    host_prediction: twins.HostPrediction
    host_null: validate.HostNullReport | None
    kernels: kernels.KernelSet
    recovery: dict[str, dict]
    population_fit: model.PopulationFit
    linear_summaries: dict[str, dict] | None
    residuals: bins.ResidualFit | None
    binned_sources: SourceTable
    balance: validate.BalanceReport | None
    ppc: validate.PPCReport | None


def _outer_r_luminosity(
    table: SourceTable, *, cosmology: Cosmology, r_wavelength_angstrom: float
) -> np.ndarray:
    log_outer_r = table.frame["log_outer_r"].to_numpy(dtype=float, na_value=np.nan)
    z = table.frame["z"].to_numpy(dtype=float, na_value=np.nan)
    dist = cosmology.luminosity_distance(z).to_value("cm")
    c_um_s = C_ANGSTROM_S / 1e4
    lam_r_um = r_wavelength_angstrom / 1e4
    return (
        log_outer_r
        + 2.0 * np.log10(dist)
        + np.log10(4.0 * np.pi * AB_NMGY_CGS * c_um_s / lam_r_um)
    )


def run(
    agn: SourceTable,
    controls: SourceTable,
    *,
    config: RunConfig,
) -> RunResult:
    """Run calibration, host subtraction, fitting, binning, and checks in memory."""
    if config.kernels is not None:
        if config.kernels.photometry_convention != config.photometry_convention:
            raise ContractError(
                "RunConfig photometry_convention "
                f"({config.photometry_convention!r}) does not match prebuilt "
                f"kernels ({config.kernels.photometry_convention!r})"
            )
    else:
        assert config.kernel_config is not None
        if config.kernel_config.photometry_convention != config.photometry_convention:
            raise ContractError(
                "RunConfig photometry_convention "
                f"({config.photometry_convention!r}) does not match "
                f"kernel_config ({config.kernel_config.photometry_convention!r})"
            )
    if controls.frame["source_id"].isin(agn.id_strings()).any():
        raise ContractError("AGN and control tables must have disjoint source_ids")
    _require(controls, ("role",), context="pipeline control")

    # Stage 1: calibration, optical host features, and twin host subtraction
    if config.luminosity_calibration is not None:
        assert config.mass_calibration is not None
        agn_cal = calibration.broad_line_properties(
            agn,
            cosmology=config.cosmology,
            luminosity_calibration=config.luminosity_calibration,
            mass_calibration=config.mass_calibration,
        )
    else:
        _require(agn, ("log_l5100_ha",), context="pipeline AGN")
        agn_cal = agn

    ref_raw = SourceTable(controls.frame.loc[controls.frame["role"].eq("reference")])
    if len(ref_raw) == 0:
        raise ContractError("controls must contain rows with role='reference'")
    ref_feat = twins.host_features(
        ref_raw,
        cosmology=config.cosmology,
        config=config.optical,
        nuclear_log_l5100_key=None,
    )
    wise_ok = np.isfinite(
        ref_feat.frame[[f"flux_{b}" for b in config.bands]].to_numpy(
            dtype=float, na_value=np.nan
        )
    ).all(axis=1)
    ref_wise = SourceTable(ref_feat.frame.loc[wise_ok])

    agn_feat = twins.host_features(
        agn_cal,
        cosmology=config.cosmology,
        config=config.optical,
        nuclear_log_l5100_key="log_l5100_ha",
    )
    agn_pred = twins.predict_host(
        agn_feat,
        ref_wise,
        config=config.match,
        bands=config.bands,
        return_neighbors=False,
    )
    conv_w2 = validate._conversion(
        agn_pred.sources.column("z").astype(float),
        config.cosmology,
        config.w2_wavelength_micron,
    )
    log_outer_r_lum = _outer_r_luminosity(
        agn_pred.sources,
        cosmology=config.cosmology,
        r_wavelength_angstrom=config.optical.wavelengths_angstrom[1],
    )
    agn_prepared = agn_pred.sources.assign(
        delta_w2=agn_pred.sources.column("excess_w2"),
        conv_w2=conv_w2,
        log_outer_r_lum=log_outer_r_lum,
    )

    # Optional Stage 1/2 host null & support tagging
    host_null_report: validate.HostNullReport | None = None
    if config.null is not None:
        assert config.null_seed is not None
        null_raw = SourceTable(
            controls.frame.loc[controls.frame["role"].isin(config.null_roles)]
        )
        null_feat = twins.host_features(
            null_raw,
            cosmology=config.cosmology,
            config=config.optical,
            nuclear_log_l5100_key=None,
        )
        host_null_report = validate.assess_host_null(
            null_feat,
            ref_wise,
            cosmology=config.cosmology,
            config=config.null,
            rng=np.random.default_rng(config.null_seed),
        )
        thresholds = {
            int(m): info["threshold"]
            for m, info in host_null_report.support.items()
            if info["threshold"] is not None
        }
        dist_k = agn_prepared.frame["distance_k"].to_numpy(dtype=float, na_value=np.nan)
        mm = agn_prepared.frame["match_mask"].to_numpy(dtype=int)
        thresh_arr = np.array([thresholds.get(int(m), np.nan) for m in mm], dtype=float)
        valid_support = np.isfinite(dist_k) & np.isfinite(thresh_arr)
        outside = pd.Series(pd.NA, index=agn_prepared.frame.index, dtype="boolean")
        outside.iloc[np.flatnonzero(valid_support)] = (
            dist_k[valid_support] > thresh_arr[valid_support]
        )
        df_sup = agn_prepared.frame.copy()
        df_sup["outside_support"] = outside
        agn_prepared = SourceTable(df_sup, copy=False)

    # Stage 2: noise kernels (prebuilt or built from role='kernel' controls)
    if config.kernels is not None:
        kernel_set = config.kernels
    else:
        assert (
            config.injection is not None
            and config.kernel_config is not None
            and config.kernel_seed is not None
        )
        kern_raw = SourceTable(controls.frame.loc[controls.frame["role"].eq("kernel")])
        if len(kern_raw) == 0:
            raise ContractError(
                "controls must contain rows with role='kernel' to build kernels"
            )
        if config.pairs is not None:
            pair_table = config.pairs
        else:
            assert config.pair is not None and config.pair_seed is not None
            kern_feat = twins.host_features(
                kern_raw,
                cosmology=config.cosmology,
                config=config.optical,
                nuclear_log_l5100_key=None,
            )
            pair_table = validate.pair_controls(
                agn_prepared,
                kern_feat,
                config=config.pair,
                rng=np.random.default_rng(config.pair_seed),
            )
        _require(agn_prepared, ("kernel_layer",), context="pipeline kernel-build")
        lum_by_layer = {}
        for layer in config.kernel_config.layers:
            vals = agn_prepared.frame.loc[
                agn_prepared.frame["kernel_layer"].eq(layer), "log_l5100_ha"
            ].to_numpy(dtype=float, na_value=np.nan)
            lum_by_layer[layer] = vals[np.isfinite(vals)]
        kernel_fit = kernels.fit_noise_kernels(
            kern_raw,
            ref_wise,
            pair_table,
            lum_by_layer,
            cosmology=config.cosmology,
            optical_config=config.optical,
            match_config=config.match,
            injection_config=config.injection,
            kernel_config=config.kernel_config,
            seed=config.kernel_seed,
            return_draws=False,
        )
        kernel_set = kernel_fit.kernels
        if kernel_set.photometry_convention != config.photometry_convention:
            raise ContractError(
                "RunConfig photometry_convention "
                f"({config.photometry_convention!r}) does not match built "
                f"kernels ({kernel_set.photometry_convention!r})"
            )

    # Optional held-out recovery checks
    recovery_reports: dict[str, dict] = {}
    if config.recovery:
        assert config.injection is not None
        held_raw = SourceTable(controls.frame.loc[controls.frame["role"].eq("heldout")])
        if len(held_raw) == 0:
            raise ContractError(
                "controls must contain rows with role='heldout' for recovery checks"
            )
        _require(agn_prepared, ("kernel_layer",), context="pipeline recovery")
        for rec_cfg, rec_seeds in config.recovery:
            vals = agn_prepared.frame.loc[
                agn_prepared.frame["kernel_layer"].eq(rec_cfg.layer), "log_l5100_ha"
            ].to_numpy(dtype=float, na_value=np.nan)
            lums = vals[np.isfinite(vals)]
            recovery_reports[rec_cfg.layer] = validate.check_recovery(
                held_raw,
                ref_wise,
                kernel_set,
                luminosities=lums,
                cosmology=config.cosmology,
                optical_config=config.optical,
                match_config=config.match,
                injection_config=config.injection,
                config=rec_cfg,
                seeds=rec_seeds,
            )

    # Subset for population fit and downstream binning
    if config.fit_selection_key is not None:
        _require(
            agn_prepared,
            (config.fit_selection_key,),
            context="pipeline fit-selection",
        )
        sel_mask = agn_prepared.frame[config.fit_selection_key].to_numpy(dtype=bool)
        fit_inputs = SourceTable(agn_prepared.frame.loc[sel_mask])
    else:
        fit_inputs = agn_prepared

    pop_fit = model.fit_population(
        fit_inputs,
        kernel_set,
        config=config.fit,
        rng=np.random.default_rng(config.fit_seed),
    )
    post = model.posterior(
        fit_inputs,
        kernel_set,
        pop_fit,
        grid=config.fit.grid,
    )
    post = post.assign(eligible_bin=post.frame["fit_status"].eq("ok").to_numpy(bool))

    linear_summaries: dict[str, dict] | None = None
    if config.linear is not None:
        assert config.linear_seed is not None
        rng_lin = np.random.default_rng(config.linear_seed)
        linear_summaries = {}
        fg = post.column("fit_group")
        for label in dict.fromkeys(fg):
            sub_lin = SourceTable(post.frame.loc[fg == label])
            linear_summaries[str(label)] = model.linear_summary(
                sub_lin, config=config.linear, rng=rng_lin
            )

    # Stage 3: cells, OLS residualization, equal-n bins, balance, and PPC
    work = post
    if config.cells is not None:
        work = bins.make_cells(work, config=config.cells)

    residual_fit: bins.ResidualFit | None = None
    if config.ols is not None:
        if config.redshift_covariate_key is not None:
            work = bins.add_redshift_covariate(
                work, z_key="z", out_key=config.redshift_covariate_key
            )
        rng_ols = (
            np.random.default_rng(config.ols_seed)
            if config.ols_seed is not None
            else None
        )
        residual_fit = bins.residualize(
            work,
            value_key=config.ols_value_key,
            covariate_keys=config.ols_covariate_keys,
            group_key=config.ols_group_key,
            config=config.ols,
            rng=rng_ols,
        )
        work = residual_fit.sources

    binned = bins.assign_bins(
        work,
        value_key=config.bin_value_key,
        cell_key=config.bin_cell_key,
        group_key=config.bin_group_key,
        n_fine=config.n_fine,
        merge_factor=config.merge_factor,
        eligible_key="eligible_bin",
    )

    balance_report: validate.BalanceReport | None = None
    if config.balance is not None:
        rng_bal = (
            np.random.default_rng(config.balance_seed)
            if config.balance_seed is not None
            else None
        )
        balance_report = validate.assess_balance(
            binned,
            bin_keys=config.balance_bin_keys,
            config=config.balance,
            rng=rng_bal,
        )

    ppc_report: validate.PPCReport | None = None
    if config.ppc is not None:
        assert config.ppc_seeds is not None
        ppc_report = validate.posterior_predictive(
            binned,
            kernel_set,
            pop_fit,
            binned,
            fit_config=config.fit,
            ppc_config=config.ppc,
            seeds=config.ppc_seeds,
        )

    return RunResult(
        agn_features=agn_feat,
        host_prediction=agn_pred,
        host_null=host_null_report,
        kernels=kernel_set,
        recovery=recovery_reports,
        population_fit=pop_fit,
        linear_summaries=linear_summaries,
        residuals=residual_fit,
        binned_sources=binned,
        balance=balance_report,
        ppc=ppc_report,
    )
