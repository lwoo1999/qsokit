"""Offline checks for W2 kernels, flux-space inference and held-out validation."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from astropy.cosmology import FlatLambdaCDM

from qsokit.errors import ContractError
from qsokit.lowlum import kernels, model, validate
from qsokit.lowlum.twins import MatchConfig, OpticalConfig, host_features
from qsokit.table import SourceTable

COS = FlatLambdaCDM(H0=70, Om0=0.3)
OPTICAL = OpticalConfig(
    wavelengths_angstrom=(4770.0, 6231.0, 9134.0),
    fnu_power=-0.5,
    nuclear_scale=1.0,
    fiber_fraction=0.79,
    outer_fraction=0.21,
    max_r_fraction=0.35,
    max_4000_fraction=0.4,
    nuclear_dn4000=0.96,
    dn4000_range=(0.7, 2.5),
)
MATCH = MatchConfig(
    features=("log_outer_r", "concentration_r", "dn4000"),
    k=3,
    dz=0.01,
    z_slice=0.001,
    chunk_size=16,
    mad_scale=1.4826,
)
INJECTION = validate.InjectionConfig(
    amplitude_error_dex=0.20,
    forced_mask=0,
    w1_w2_color_dex=-0.05,
    w1_wavelength_micron=3.35,
    w2_wavelength_micron=4.6,
)
GRID = model.ModelGrid(
    main_min=-3.0, main_max=2.0, main_count=101, tail_min=-8.0, tail_step=0.2
)
FIT = model.FitConfig(
    grid=GRID,
    mu_bounds=(-12.0, 2.0),
    sigma_bounds=(0.02, 2.0),
    start=(-0.8, 0.2),
    coarse_mu=(-2.0, -1.0, 0.0),
    coarse_sigma=(0.1, 0.5),
    coarse_best=2,
    maxiter=200,
    ftol=1e-13,
    gtol=2e-5,
    nm_maxiter=1000,
    nm_xatol=1e-6,
    nm_fatol=1e-8,
    n_boot=0,
    workers=1,
)


def galaxy_table(role, number, seed):
    rng = np.random.default_rng(seed)
    total = rng.uniform(60, 100, (3, number))
    concentration = rng.uniform(0.1, 0.65, (3, number))
    wise = rng.normal(35, 15, (2, number))
    return SourceTable(
        pd.DataFrame(
            {
                "source_id": [f"ext:{role}{i:02}" for i in range(number)],
                "z": rng.uniform(0.045, 0.053, number),
                "role": role,
                "dn4000": rng.uniform(1.1, 2.0, number),
                **{
                    f"flux_{band}": value
                    for band, value in zip("grz", total, strict=True)
                },
                **{
                    f"fiber_flux_{band}": value
                    for band, value in zip("grz", total * concentration, strict=True)
                },
                "flux_w1": wise[0],
                "flux_w2": wise[1],
                "ivar_w1": 0.25,
                "ivar_w2": 0.5,
            }
        )
    )


def prep(table):
    return host_features(
        table, cosmology=COS, config=OPTICAL, nuclear_log_l5100_key=None
    )


def fixed_kernels():
    row = kernels.NoiseKernel(
        ((1.0, 0.0, 1.0, 2.5),), 100, 100, 100, 100, "native", None, {}
    )
    return kernels.KernelSet(
        {(layer, m): row for layer in ("a", "b") for m in range(4)}, "synthetic", ""
    )


def test_signed_fluxes_and_frozen_posterior_all_masks():
    n = 9
    tab = SourceTable(
        pd.DataFrame(
            {
                "source_id": [f"ext:source{i}" for i in range(n)],
                "kernel_layer": ["a"] * 4 + ["b"] * 5,
                "fit_group": "one",
                "match_mask": [0, 1, 2, 3] * 2 + [-1],
                "delta_w2": [-30.0, -5.0, 0.0, 0.3, 2.0, 3.0, 5.0, 100.0, np.nan],
                "sigma_tot_w2": 1.0,
                "conv_w2": 1.0,
                "log_l5100_ha": 0.0,
            }
        )
    )
    noise = fixed_kernels()
    prior = model.GroupFit(-0.1, 0.45, 0.0, True, None, None)
    post = model.posterior(tab, noise, {"one": prior}, grid=GRID)
    golden = json.loads(
        (Path(__file__).parent / "golden/lowlum_phase2.json").read_text()
    )
    for key in ("c_hat", "c_sd", "lambda_info"):
        np.testing.assert_allclose(
            post.column(key)[:-1], golden[key], atol=2e-14, rtol=0
        )
        assert np.isnan(post.column(key)[-1])
    assert post.column("missing_input").tolist() == [False] * 8 + [True]
    results = model.fit_population(
        tab,
        noise,
        config=replace(FIT, n_boot=3, workers=2),
        rng=np.random.default_rng(8),
    )
    assert len(results.bootstrap["one"]) == 3
    np.testing.assert_allclose(
        results.sources.column("log_likelihood_zero")[:-1],
        kernels.mixture_logpdf(tab.column("delta_w2")[:-1], ((1.0, 0.0, 1.0, 2.5),)),
        atol=2e-14,
    )
    incomplete = replace(
        noise, kernels={k: row for k, row in noise.kernels.items() if k != ("b", 3)}
    )
    with pytest.raises(ContractError, match="No available noise kernel"):
        model.posterior(tab, incomplete, results, grid=GRID)
    lin = model.linear_summary(
        tab,
        config=model.LinearConfig(
            trim_fraction=0.0,
            ivw_cap_percentile=90,
            min_trim_count=5,
            min_count=1,
            n_boot=10,
            interval=(0.025, 0.975),
            additive_zero_ratio=1.0,
        ),
        rng=np.random.default_rng(8),
    )
    assert lin["raw"]["R_lum"] == tab.column("delta_w2")[:-1].mean()
    assert lin["zero_subtracted"]["R_lum"] == lin["raw"]["R_lum"] - 1.0


def test_pair_repeats_and_sparse_kernel_serialization():
    reference = prep(galaxy_table("reference", 16, 31))
    controls = galaxy_table("kernel", 8, 32)
    targets = prep(galaxy_table("heldout", 3, 33)).assign(kernel_layer=["a"] * 3)
    pair_config = validate.PairConfig(
        features=("log_outer_r",),
        feature_scales=(0.4,),
        dz=0.01,
        z_slice=0.001,
        candidates=20,
        repeats=2,
        per_target=3,
    )
    pairs = validate.pair_controls(
        targets, prep(controls), config=pair_config, rng=np.random.default_rng(1)
    )
    assert len(pairs) == 18
    assert (
        pairs.groupby(["target_source_id", "replicate"])
        .control_source_id.nunique()
        .eq(3)
        .all()
    )
    assert pairs.groupby("target_source_id").size().eq(6).all()
    mixture = kernels.MixtureConfig(
        components=(1, 2),
        nu_floor=1.5,
        scale_floor=0.001,
        center_quantiles=(0.1, 0.9),
        init_scale=0.6,
        init_nu_above_floor=3.0,
        starts=2,
        perturbation=0.3,
        maxiter=500,
        xatol=1e-4,
        fatol=1.0,
        adaptive=True,
    )
    config = kernels.KernelConfig(
        layers=("a",),
        min_weighted_native=20,
        min_unique_preferred=4,
        min_unique_available=2,
        seed_offset=7,
        layer_stride=13,
        photometry_convention="synthetic",
        mixture=mixture,
    )
    result = kernels.fit_noise_kernels(
        controls,
        reference,
        pairs,
        {"a": [42.0]},
        cosmology=COS,
        optical_config=OPTICAL,
        match_config=MATCH,
        injection_config=INJECTION,
        kernel_config=config,
        seed=51,
        return_draws=True,
    )
    assert set(result.kernels.kernels) == {("a", i) for i in range(4)}
    assert result.kernels.kernels["a", 3].available
    assert result.kernels.kernels["a", 3].source != "native"
    assert (
        kernels.KernelSet.from_dict(json.loads(json.dumps(result.kernels.to_dict())))
        == result.kernels
    )
    assert (result.draws["a", None, "native"].column("injected_w2") == 0).all()
    tiny = SourceTable(controls.frame.iloc[:1])
    unavailable = kernels.fit_noise_kernels(
        tiny,
        reference,
        pairs.iloc[0:0],
        {"a": [42.0]},
        cosmology=COS,
        optical_config=OPTICAL,
        match_config=MATCH,
        injection_config=INJECTION,
        kernel_config=config,
        seed=51,
        return_draws=False,
    )
    assert not any(row.available for row in unavailable.kernels.kernels.values())
    assert unavailable.kernels.kernels["a", 3].source == "full_pool_forced_mask"
    assert not unavailable.draws


def test_heldout_check_includes_explicit_amplitude_zero():
    reference = prep(galaxy_table("reference", 30, 41))
    heldout = galaxy_table("heldout", 16, 42).assign(flux_w2=np.full(16, -40.0))
    profile = model.ProfileConfig(
        coarse_mu=(-10.0, -4.0, 0.0),
        coarse_sigma=(0.02, 0.5),
        coarse_best=3,
        extra_starts=((-11.0, 0.02),),
        mu_probes=(-12.0, -8.0, -4.0, -2.0, 0.0, 1.0),
        sigma_probes=5,
        lr_target=2.71,
        root_xtol=0.0001,
    )
    cfg = validate.RecoveryConfig(
        layer="a",
        fit=FIT,
        profile=profile,
        base_mu=-0.5,
        nominal_log_l5100=42.0,
        mu_offsets=(0.0,),
        sigmas=(0.2,),
        zero_lum_seed=11,
        zero_optical_seed=21,
        optical_seed_offset=32,
        lum_seed_offset=41,
        max_lr=4,
        upper_margin=1.5,
        max_abs_mu_bias=0.05,
        max_abs_sigma_bias=0.05,
    )
    result = validate.check_recovery(
        heldout,
        reference,
        fixed_kernels(),
        luminosities=[42.0],
        cosmology=COS,
        optical_config=OPTICAL,
        match_config=MATCH,
        injection_config=INJECTION,
        config=cfg,
        seeds=(11,),
    )
    zero = result["zero"]
    assert zero["fit"].boundary == "A=0"
    assert zero["fit"].nll == pytest.approx(zero["null_nll"], abs=2e-14)
    assert zero["lr"] == pytest.approx(0.0, abs=2e-14)
    assert zero["mu_upper95"] < -0.5
    assert len(result["cells"][0.0, 0.2]["seeds"]) == 1


def test_host_null_reports_counts_support_and_pressure_color():
    reference = prep(galaxy_table("reference", 30, 71))
    controls = prep(galaxy_table("heldout", 16, 72))
    config = validate.NullConfig(
        match=MATCH,
        proxy_features=("log_outer_g", "log_outer_r", "log_outer_z", "z"),
        proxy_wavelength_angstrom=6231.0,
        correlation_features=("dn4000", "concentration_r"),
        correlation_control="log_outer_r",
        max_abs_median=0.03,
        max_abs_rank_correlation=0.1,
        pressure_concentration=0.30,
        pressure_max_median=0.05,
        w1_w2_frequency_ratio=4.60 / 3.35,
        color_range=(-0.10, 0.10),
        score_threshold=3,
        support_masks=(0, 1, 2, 3),
        support_quantile=0.99,
        n_boot=10,
        interval=(0.025, 0.975),
    )
    result = validate.assess_host_null(
        controls, reference, cosmology=COS, config=config, rng=np.random.default_rng(73)
    )
    assert result.sources.id_strings().tolist() == controls.id_strings().tolist()
    assert all(item["n"] == len(controls) for item in result.support.values())
    assert result.pressure["n"] == int(
        (controls.column("observed_concentration_r") > 0.30).sum()
    )
    assert result.pressure["n"] == result.pressure["color"]["n_paired"]
    assert set(result.correlations) == {
        "dn4000",
        "concentration_r",
        "optical_luminosity_proxy",
        "optical_proxy_partial",
    }


def test_posterior_zero_support_returns_no_support_status():
    narrow = kernels.NoiseKernel(
        ((1.0, 0.0, 1.0, 500.0),), 100, 100, 100, 100, "native", None, {}
    )
    kset = kernels.KernelSet({("L1", 0): narrow}, "synthetic", "hash")
    inputs = SourceTable.from_records(
        [
            {
                "source_id": "ext:ok0",
                "fit_group": "G1",
                "kernel_layer": "L1",
                "match_mask": 0,
                "delta_w2": 1.0e-4,
                "sigma_tot_w2": 1.0,
                "conv_w2": 1.0,
                "log_l5100_ha": 1.0,
            },
            {
                "source_id": "ext:no_overlap",
                "fit_group": "G1",
                "kernel_layer": "L1",
                "match_mask": 0,
                "delta_w2": 100.0,
                "sigma_tot_w2": 1.0e-2,
                "conv_w2": 1.0,
                "log_l5100_ha": 1.0,
            },
        ]
    )
    # Prior peaks at mu=-5.0 (p=0 above c~0), while row 1 density peaks at c=1.0
    # with zero numerical overlap on the grid.
    prior = {"G1": model.GroupFit(-5.0, 0.05, 0.0, True, None, None)}
    out = model.posterior(inputs, kset, prior, grid=GRID)
    assert out.column("fit_status").tolist() == ["ok", "no_support"]
    assert out.column("missing_input").tolist() == [False, False]
    assert np.isfinite(out.column("c_hat")[0])
    for col in ("c_hat", "c_sd", "lambda_info"):
        assert np.isnan(out.column(col)[1])
