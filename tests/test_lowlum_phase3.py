"""Offline synthetic tests for cells, OLS residuals, binning, balance, PPC, and run."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from astropy.cosmology import FlatLambdaCDM

from qsokit.errors import ContractError
from qsokit.lowlum import RunConfig, bins, kernels, model, run, validate
from qsokit.lowlum.twins import MatchConfig, OpticalConfig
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
    dz=0.02,
    z_slice=0.005,
    chunk_size=16,
    mad_scale=1.4826,
)
GRID = model.ModelGrid(
    main_min=-3.0, main_max=2.0, main_count=101, tail_min=-8.0, tail_step=0.2
)
FIT = model.FitConfig(
    grid=GRID,
    mu_bounds=(-12.0, 2.0),
    sigma_bounds=(0.02, 2.0),
    start=(-0.5, 0.3),
    coarse_mu=(-1.5, -0.5, 0.2),
    coarse_sigma=(0.15, 0.4),
    coarse_best=2,
    maxiter=200,
    ftol=1e-13,
    gtol=2e-5,
    nm_maxiter=500,
    nm_xatol=1e-6,
    nm_fatol=1e-8,
    n_boot=0,
    workers=1,
)


def _synthetic_binned_sources(n_per_group: int = 90, seed: int = 42) -> SourceTable:
    rng = np.random.default_rng(seed)
    n = 2 * n_per_group
    groups = ["G1"] * n_per_group + ["G2"] * n_per_group
    z = rng.uniform(0.02, 0.09, n)
    log_l5100 = np.concatenate(
        [rng.uniform(42.5, 43.0, n_per_group), rng.uniform(43.0, 43.8, n_per_group)]
    )
    log_mbh = 0.55 * (log_l5100 - 42.5) + 6.8 + rng.normal(0.0, 0.35, n)
    host = rng.normal(43.8, 0.35, n)
    ha_flux = rng.uniform(1e-14, 5e-14, n)
    dec_true = 10.0 ** rng.normal(0.6, 0.12, n)
    hb_flux = ha_flux / dec_true
    hb_snr = rng.uniform(1.0, 12.0, n)
    eligible = np.ones(n, dtype=bool)
    eligible[0] = False
    eligible[n_per_group] = False
    c_hat = (
        0.18 * (log_l5100 - 43.0)
        + 2.5 * np.log10(1.0 + z)
        - 0.25 * (log_mbh - 7.0)
        + 0.4 * (np.log10(dec_true) - 0.6)
        + rng.normal(0.0, 0.28, n)
    )
    c_hat[~eligible] = np.nan
    return SourceTable(
        pd.DataFrame(
            {
                "source_id": [f"ext:syn{i:04d}" for i in range(n)],
                "fit_group": groups,
                "z": z,
                "log_l5100_ha": log_l5100,
                "log_mbh": log_mbh,
                "log_outer_r_lum": host,
                "ha_flux": ha_flux,
                "hb_flux": hb_flux,
                "hb_snr": hb_snr,
                "c_hat": c_hat,
                "eligible": eligible,
            }
        )
    )


def test_make_cells_host_only_decrement_and_undet_host_modes():
    tab = _synthetic_binned_sources(n_per_group=60, seed=101)

    # 1. Host-only strata
    cfg_host = bins.CellConfig(
        group_key="fit_group",
        host_key="log_outer_r_lum",
        eligible_key="eligible",
        n_host=3,
        n_decrement=None,
        ha_flux_key=None,
        hb_flux_key=None,
        hb_snr_key=None,
        hb_snr_min=None,
        decrement_key=None,
        hb_detected_key=None,
        stratify_undetected_by_host=False,
        host_missing_cell=False,
    )
    out_h = bins.make_cells(tab, config=cfg_host)
    assert out_h.frame.loc[~tab.frame["eligible"], "cell"].eq("").all()
    assert out_h.frame.loc[~tab.frame["eligible"], "host_stratum"].isna().all()
    assert set(out_h.frame.loc[tab.frame["eligible"], "cell"]) == {
        f"{g}_h{h}" for g in ("G1", "G2") for h in range(3)
    }

    # 2. Host x decrement with single undetected cell per group
    cfg_ext = bins.CellConfig(
        group_key="fit_group",
        host_key="log_outer_r_lum",
        eligible_key="eligible",
        n_host=3,
        n_decrement=3,
        ha_flux_key="ha_flux",
        hb_flux_key="hb_flux",
        hb_snr_key="hb_snr",
        hb_snr_min=3.0,
        decrement_key=None,
        hb_detected_key=None,
        stratify_undetected_by_host=False,
        host_missing_cell=False,
    )
    out_e = bins.make_cells(tab, config=cfg_ext)
    elig = tab.frame["eligible"].to_numpy(bool)
    assert set(out_e.frame.loc[elig, "cell"]) == {
        *(f"{g}_h{h}_e{e}" for g in ("G1", "G2") for h in range(3) for e in range(3)),
        "G1_undet",
        "G2_undet",
    }
    assert out_e.frame["host_stratum"].dtype == pd.Int64Dtype()
    assert out_e.frame["ext_stratum"].dtype == pd.Int64Dtype()
    assert out_e.frame.loc[~elig, "ext_stratum"].isna().all()

    # 3. Precomputed decrement with undetected host stratification + missing-host cell
    host_with_nan = tab.column("log_outer_r_lum").copy()
    host_with_nan[5] = np.nan
    tab2 = out_e.assign(log_outer_r_lum=host_with_nan)
    cfg_a1 = bins.CellConfig(
        group_key="fit_group",
        host_key="log_outer_r_lum",
        eligible_key="eligible",
        n_host=3,
        n_decrement=3,
        ha_flux_key=None,
        hb_flux_key=None,
        hb_snr_key=None,
        hb_snr_min=None,
        decrement_key="balmer_dec",
        hb_detected_key="hb_detected",
        stratify_undetected_by_host=True,
        host_missing_cell=True,
    )
    out_a1 = bins.make_cells(tab2, config=cfg_a1)
    assert out_a1.frame.loc[5, "cell"] == "G1_host_missing"
    assert bool(out_a1.frame.loc[5, "host_missing"])
    assert any(c.startswith("G1_undet_h") for c in out_a1.column("cell"))

    # Non-finite host without host_missing_cell raises ContractError
    with pytest.raises(ContractError):
        bins.make_cells(tab2, config=cfg_ext)


def test_residualize_ols_accuracy_and_contracts():
    tab = _synthetic_binned_sources(n_per_group=120, seed=202)
    tab = bins.add_redshift_covariate(tab, z_key="z", out_key="log10_1pz")
    cfg = bins.OLSConfig(
        add_intercept=True,
        n_boot=50,
        interval=(0.025, 0.975),
        orthogonality_tol=1e-10,
        eligible_key="eligible",
        residual_key="c_hat_k",
    )
    res = bins.residualize(
        tab,
        value_key="c_hat",
        covariate_keys=("log_l5100_ha", "log10_1pz", "log_mbh"),
        group_key="fit_group",
        config=cfg,
        rng=np.random.default_rng(7),
    )
    assert set(res.groups) == {"G1", "G2"}
    for g_fit in res.groups.values():
        assert g_fit.rank == 4
        assert abs(g_fit.coefficients["log_mbh"]["value"] - (-0.25)) < 0.15
        assert len(g_fit.coefficients["log_mbh"]["ci"]) == 2
    elig = tab.frame["eligible"].to_numpy(bool)
    assert res.sources.frame.loc[~elig, "c_hat_k"].isna().all()
    assert res.sources.frame.loc[elig, "c_hat_k"].notna().all()

    # Rank-deficient covariate design raises ContractError
    dup_tab = tab.assign(dup_mbh=tab.column("log_mbh") * 2.0)
    with pytest.raises(ContractError):
        bins.residualize(
            dup_tab,
            value_key="c_hat",
            covariate_keys=("log_mbh", "dup_mbh"),
            group_key="fit_group",
            config=cfg,
            rng=np.random.default_rng(7),
        )

    # Non-finite value on eligible row raises ContractError
    bad_y = tab.column("c_hat").copy()
    bad_y[2] = np.nan
    with pytest.raises(ContractError):
        bins.residualize(
            tab.assign(c_hat=bad_y),
            value_key="c_hat",
            covariate_keys=("log_l5100_ha", "log10_1pz", "log_mbh"),
            group_key="fit_group",
            config=cfg,
            rng=np.random.default_rng(7),
        )


def test_assign_bins_ties_small_cells_and_contracts():
    # Ties, 1-row cell (< n_fine), 2-row cell (< n_fine), and an ineligible row
    tab = SourceTable(
        pd.DataFrame(
            {
                "source_id": [f"ext:t{i:02d}" for i in range(10)],
                "fit_group": ["A"] * 7 + ["B"] * 3,
                "cell": ["c1"] * 6 + ["c_single"] + ["c_pair"] * 2 + [""],
                "val": [1.0, 1.0, 1.0, 2.0, 2.0, 3.0, 0.5, -1.0, 1.0, np.nan],
                "ok": [True] * 9 + [False],
            }
        )
    )
    out = bins.assign_bins(
        tab,
        value_key="val",
        cell_key="cell",
        group_key="fit_group",
        n_fine=6,
        merge_factor=2,
        eligible_key="ok",
    )
    # Tie preservation in c1: ranks 0..5 map directly to 1..6
    assert out.frame.loc[:5, "bin_fine"].tolist() == [1, 2, 3, 4, 5, 6]
    assert out.frame.loc[:5, "bin_coarse"].tolist() == [1, 1, 2, 2, 3, 3]
    # 1-row cell gets fine=1, coarse=1; 2-row cell gets (0*6)//2+1=1, (1*6)//2+1=4
    assert int(out.frame.loc[6, "bin_fine"]) == 1
    assert out.frame.loc[7:8, "bin_fine"].tolist() == [1, 4]
    assert out.frame.loc[7:8, "bin_coarse"].tolist() == [1, 2]
    # Ineligible row is <NA>; group columns isolate groups; preserve nullable Int64
    for col in (
        "bin_fine",
        "bin_coarse",
        "bin_fine_A",
        "bin_coarse_A",
        "bin_fine_B",
        "bin_coarse_B",
    ):
        assert out.frame[col].dtype == pd.Int64Dtype()
    assert pd.isna(out.frame.loc[9, "bin_fine"])
    assert out.frame.loc[7:8, "bin_fine_A"].isna().all()
    assert out.frame.loc[:6, "bin_fine_B"].isna().all()

    with pytest.raises(ContractError):
        bins.assign_bins(
            tab,
            value_key="val",
            cell_key="cell",
            group_key="fit_group",
            n_fine=6,
            merge_factor=4,
            eligible_key="ok",
        )


def test_assess_balance_and_compare_bin_assignments():
    tab = _synthetic_binned_sources(n_per_group=90, seed=303)
    tab = bins.add_redshift_covariate(tab, z_key="z", out_key="log10_1pz")
    cfg_cell = bins.CellConfig(
        group_key="fit_group",
        host_key="log_outer_r_lum",
        eligible_key="eligible",
        n_host=3,
        n_decrement=3,
        ha_flux_key="ha_flux",
        hb_flux_key="hb_flux",
        hb_snr_key="hb_snr",
        hb_snr_min=3.0,
        decrement_key=None,
        hb_detected_key=None,
        stratify_undetected_by_host=False,
        host_missing_cell=False,
    )
    tab = bins.make_cells(tab, config=cfg_cell)
    tab = bins.assign_bins(
        tab,
        value_key="c_hat",
        cell_key="cell",
        group_key="fit_group",
        n_fine=6,
        merge_factor=2,
        eligible_key="eligible",
    )
    tab = tab.assign(bin_raw_coarse=tab.frame["bin_coarse"])
    res = bins.residualize(
        tab,
        value_key="c_hat",
        covariate_keys=("log_l5100_ha", "log10_1pz", "log_mbh"),
        group_key="fit_group",
        config=bins.OLSConfig(
            add_intercept=True,
            n_boot=20,
            interval=(0.025, 0.975),
            orthogonality_tol=1e-10,
            eligible_key="eligible",
            residual_key="c_hat_k",
        ),
        rng=np.random.default_rng(11),
    ).sources
    res = bins.assign_bins(
        res,
        value_key="c_hat_k",
        cell_key="cell",
        group_key="fit_group",
        n_fine=6,
        merge_factor=2,
        eligible_key="eligible",
    )
    bal_cfg = validate.BalanceConfig(
        median_keys=("log_mbh", "log_outer_r_lum"),
        rate_keys=("hb_detected",),
        log_median_keys=("balmer_dec",),
        detected_mask_key="hb_detected",
        n_boot=40,
        interval=(0.025, 0.975),
        compare_pairs=(("bin_raw_coarse", "bin_coarse"),),
    )
    report = validate.assess_balance(
        res,
        bin_keys=("bin_coarse", "bin_fine"),
        config=bal_cfg,
        rng=np.random.default_rng(13),
    )
    assert set(report.by_bin_key) == {"bin_coarse", "bin_fine"}
    dlog = report.by_bin_key["bin_coarse"]["top_minus_bottom"]["log_medians"][
        "balmer_dec"
    ]["log10_median"]["diff"]
    assert abs(dlog) < 0.08
    comp = report.comparisons[("bin_raw_coarse", "bin_coarse")]
    assert comp["n"] == int(tab.frame["eligible"].sum())
    assert 0.0 < comp["same_fraction"] <= 1.0

    # Permuted order alignment check by source_id
    permuted = SourceTable(res.frame.iloc[::-1].reset_index(drop=True))
    comp_perm = validate.compare_bin_assignments(
        res, permuted, key_a="bin_raw_coarse", key_b="bin_coarse"
    )
    assert comp_perm == comp


def test_posterior_predictive_with_and_without_residualization():
    rng = np.random.default_rng(404)
    n = 60
    row = kernels.NoiseKernel(
        ((1.0, 0.0, 1.0, 4.0),), 100, 100, 100, 100, "native", None, {}
    )
    kset = kernels.KernelSet(
        {(lay, m): row for lay in ("L1", "L2") for m in range(4)}, "synthetic", "hash"
    )
    tab = SourceTable(
        pd.DataFrame(
            {
                "source_id": [f"ext:p{i:03d}" for i in range(n)],
                "fit_group": ["G1"] * 30 + ["G2"] * 30,
                "kernel_layer": ["L1"] * 30 + ["L2"] * 30,
                "match_mask": [0, 1, 2, 3] * 15,
                "sigma_tot_w2": np.full(n, 0.5),
                "conv_w2": np.full(n, 1e-42),
                "log_l5100_ha": rng.uniform(42.6, 43.4, n),
                "z": rng.uniform(0.03, 0.08, n),
                "log_mbh": rng.uniform(6.5, 8.0, n),
                "cell": [f"G1_h{i % 3}" for i in range(30)]
                + [f"G2_h{i % 3}" for i in range(30)],
            }
        )
    )
    tab = bins.add_redshift_covariate(tab, z_key="z", out_key="log10_1pz")
    priors = {
        "G1": model.GroupFit(0.1, 0.4, 0.0, True, None, None),
        "G2": model.GroupFit(0.05, 0.35, 0.0, True, None, None),
    }
    ppc_cfg = validate.PPCConfig(
        truth_modes=(("ha_truth", "none", 0.0), ("cont_truth", "additive", 0.16)),
        cell_key="cell",
        n_fine=6,
        merge_factor=2,
        residual_covariate_keys=("log_l5100_ha", "log10_1pz", "log_mbh"),
        residual_add_intercept=True,
        quantiles=(0.16, 0.84),
        return_seeds=True,
    )
    seeds = validate.make_ppc_seeds(
        ("G1", "G2"),
        ("ha_truth", "cont_truth"),
        base_seed=1000,
        n_seeds=3,
        group_stride=10000,
        mode_stride=1000,
    )
    rep = validate.posterior_predictive(
        tab, kset, priors, tab, fit_config=FIT, ppc_config=ppc_cfg, seeds=seeds
    )
    assert set(rep.groups) == {"G1", "G2"}
    assert rep.merged is not None and set(rep.merged) == {"ha_truth", "cont_truth"}
    assert rep.merged["ha_truth"]["summary"]["coarse_same_bin"]["median"] > 0.5
    assert len(rep.groups["G1"]["ha_truth"]["seeds"]) == 3


def test_end_to_end_run_in_memory():
    rng = np.random.default_rng(505)
    # Build synthetic reference + kernel controls and broad-line AGN
    n_ref, n_agn = 80, 36
    ref_tot = rng.uniform(60, 120, (3, n_ref))
    ref_con = rng.uniform(0.15, 0.55, (3, n_ref))
    ref_wise = rng.normal(30, 8, (2, n_ref))
    controls = SourceTable(
        pd.DataFrame(
            {
                "source_id": [f"ext:ref{i:03d}" for i in range(n_ref)],
                "z": rng.uniform(0.045, 0.055, n_ref),
                "role": "reference",
                "dn4000": rng.uniform(1.1, 1.9, n_ref),
                **{f"flux_{b}": v for b, v in zip("grz", ref_tot, strict=True)},
                **{
                    f"fiber_flux_{b}": v
                    for b, v in zip("grz", ref_tot * ref_con, strict=True)
                },
                "flux_w1": ref_wise[0],
                "flux_w2": ref_wise[1],
                "ivar_w1": 0.5,
                "ivar_w2": 0.5,
            }
        )
    )
    agn_tot = rng.uniform(70, 130, (3, n_agn))
    agn_con = rng.uniform(0.2, 0.5, (3, n_agn))
    agn_z = rng.uniform(0.046, 0.054, n_agn)
    ha_flux = rng.uniform(2e-14, 6e-14, n_agn)
    hb_flux = ha_flux / rng.uniform(3.2, 5.5, n_agn)
    agn = SourceTable(
        pd.DataFrame(
            {
                "source_id": [f"ext:agn{i:03d}" for i in range(n_agn)],
                "z": agn_z,
                "fit_group": "G1",
                "kernel_layer": "L1",
                "dn4000": rng.uniform(1.1, 1.8, n_agn),
                **{f"flux_{b}": v for b, v in zip("grz", agn_tot, strict=True)},
                **{
                    f"fiber_flux_{b}": v
                    for b, v in zip("grz", agn_tot * agn_con, strict=True)
                },
                "flux_w1": rng.normal(45, 10, n_agn),
                "flux_w2": rng.normal(55, 12, n_agn),
                "ivar_w1": 0.5,
                "ivar_w2": 0.5,
                "ha_flux": ha_flux,
                "ha_fwhm": rng.uniform(1500, 4500, n_agn),
                "hb_flux": hb_flux,
                "hb_snr": rng.uniform(2.0, 10.0, n_agn),
            }
        )
    )
    krow = kernels.NoiseKernel(
        ((1.0, 0.0, 1.0, 4.0),), 100, 100, 100, 100, "native", None, {}
    )
    kset = kernels.KernelSet({("L1", m): krow for m in range(4)}, "synthetic", "hash")

    cfg = RunConfig(
        cosmology=COS,
        photometry_convention="synthetic",
        luminosity_calibration="gh05_ha",
        mass_calibration="gh05_ha_virial",
        optical=OPTICAL,
        match=MATCH,
        bands=("w1", "w2"),
        w2_wavelength_micron=4.6,
        fit=FIT,
        cells=bins.CellConfig(
            group_key="fit_group",
            host_key="log_outer_r_lum",
            eligible_key="eligible_bin",
            n_host=2,
            n_decrement=2,
            ha_flux_key="ha_flux",
            hb_flux_key="hb_flux",
            hb_snr_key="hb_snr",
            hb_snr_min=3.0,
            decrement_key=None,
            hb_detected_key=None,
            stratify_undetected_by_host=False,
            host_missing_cell=False,
        ),
        ols=bins.OLSConfig(
            add_intercept=True,
            n_boot=10,
            interval=(0.025, 0.975),
            orthogonality_tol=1e-10,
            eligible_key="eligible_bin",
            residual_key="c_hat_k",
        ),
        ols_value_key="c_hat",
        ols_covariate_keys=("log_l5100_ha", "log10_1pz", "log_mbh"),
        ols_group_key="fit_group",
        redshift_covariate_key="log10_1pz",
        bin_value_key="c_hat_k",
        bin_cell_key="cell",
        bin_group_key="fit_group",
        n_fine=6,
        merge_factor=2,
        fit_selection_key=None,
        kernels=kset,
        pair=None,
        pairs=None,
        injection=None,
        kernel_config=None,
        null=None,
        null_roles=(),
        recovery=(),
        linear=model.LinearConfig(
            trim_fraction=0.0,
            ivw_cap_percentile=90.0,
            min_trim_count=20,
            min_count=5,
            n_boot=10,
            interval=(0.025, 0.975),
            additive_zero_ratio=None,
        ),
        balance=validate.BalanceConfig(
            median_keys=("log_mbh", "log_outer_r_lum"),
            rate_keys=("hb_detected",),
            log_median_keys=("balmer_dec",),
            detected_mask_key="hb_detected",
            n_boot=10,
            interval=(0.025, 0.975),
            compare_pairs=(),
        ),
        balance_bin_keys=("bin_coarse", "bin_fine"),
        ppc=validate.PPCConfig(
            truth_modes=(("ha_truth", "none", 0.0),),
            cell_key="cell",
            n_fine=6,
            merge_factor=2,
            residual_covariate_keys=("log_l5100_ha", "log10_1pz", "log_mbh"),
            residual_add_intercept=True,
            quantiles=(0.16, 0.84),
            return_seeds=False,
        ),
        ppc_seeds={("G1", "ha_truth"): (1001, 1002)},
        pair_seed=None,
        kernel_seed=None,
        null_seed=None,
        fit_seed=42,
        linear_seed=43,
        ols_seed=44,
        balance_seed=45,
    )
    res = run(agn, controls, config=cfg)
    assert len(res.binned_sources) == n_agn
    assert res.residuals is not None and "G1" in res.residuals.groups
    assert res.balance is not None and "bin_coarse" in res.balance.by_bin_key
    assert res.ppc is not None and "ha_truth" in res.ppc.groups["G1"]
    assert res.linear_summaries is not None and "G1" in res.linear_summaries
    ok = res.binned_sources.frame["eligible_bin"].to_numpy(bool)
    assert ok.all()
    assert (
        (res.binned_sources.frame["bin_fine"] - 1) // 2 + 1
        == res.binned_sources.frame["bin_coarse"]
    ).all()
