"""Run the DESI adapter and all three stages with synthetic local FITS tables."""

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from astropy.io import fits
from prepare import LINE_COLUMNS, build_tables
from reference_config import (
    COSMOLOGY,
    FIT,
    INJECTION,
    KERNEL,
    LAYERS,
    LUMINOSITY_CALIBRATION,
    MASS_CALIBRATION,
    MATCH,
    NULL,
    OPTICAL,
    SEED,
    SELECTION,
    pair_config,
    recovery_config,
    w2_conversion,
)

from qsokit import lowlum
from qsokit.lowlum import bins, calibration, kernels, twins, validate
from qsokit.table import SourceTable

CELLS = bins.CellConfig(
    group_key="fit_group",
    host_key="log_outer_r_lum",
    eligible_key="eligible_bin",
    n_host=2,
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
OLS = bins.OLSConfig(
    add_intercept=True,
    n_boot=0,
    interval=(0.025, 0.975),
    orthogonality_tol=1e-10,
    eligible_key="eligible_bin",
    residual_key="c_resid",
)
BALANCE = validate.BalanceConfig(
    median_keys=("log_outer_r_lum",),
    rate_keys=(),
    log_median_keys=(),
    detected_mask_key=None,
    n_boot=20,
    interval=(0.025, 0.975),
    compare_pairs=(),
)


def _hdu(name, **columns):
    return fits.BinTableHDU(
        data=np.rec.fromarrays(list(columns.values()), names=list(columns)), name=name
    )


def synthetic_catalogs(directory):
    """Construct tiny FITS products with the public extension and column layout."""
    directory = Path(directory)
    fastspec_dir = directory / "fastspec"
    bgs_dir = directory / "bgs"
    fastspec_dir.mkdir()
    bgs_dir.mkdir()
    seed = np.random.default_rng(SEED)
    ids = np.r_[np.arange(1000, 1012), np.arange(2000, 2300)]
    n_agn = 12
    n = len(ids)
    z = seed.uniform(0.047, 0.051, n)
    ra = 160.0 + np.arange(n) * 0.012
    dec = np.full(n, 17.0)
    broad_flux = np.zeros(n)
    broad_flux[:n_agn] = seed.uniform(2500.0, 3700.0, n_agn)
    # One subthreshold AGN and one FASTSPEC-only wide line test the control vetoes.
    broad_flux[n_agn] = 2.0
    vac_rows = np.arange(n)
    broad_ivar = np.ones(len(vac_rows))
    broad_ivar[n_agn] = 4.0
    vac_flags = np.zeros(n, dtype=np.int64)
    vac_flags[n_agn + 8] = 1 << 11
    vac_flags[n_agn + 10] = 1 << 5
    uv_flags = np.zeros(n, dtype=np.int64)
    uv_flags[n_agn + 12] = 1 << 37
    vac = directory / "agnqso_desi.fits"
    vac_lines = dict(
        zip(
            LINE_COLUMNS,
            (
                broad_flux[vac_rows],
                broad_ivar,
                np.full(len(vac_rows), 700.0),
                broad_flux[vac_rows] / 4,
                np.ones(len(vac_rows)),
                np.full(len(vac_rows), 650.0),
            ),
            strict=True,
        )
    )
    fits.HDUList(
        [
            fits.PrimaryHDU(),
            _hdu(
                "AGNCAT",
                TARGETID=ids[vac_rows],
                TARGET_RA=ra[vac_rows],
                TARGET_DEC=dec[vac_rows],
                Z=z[vac_rows],
                ZWARN=np.zeros(len(vac_rows), dtype=int),
                SPECTYPE=np.where(vac_rows < n_agn, "QSO", "GALAXY"),
                AGN_MASKBITS=vac_flags,
                OPT_UV_TYPE=uv_flags,
            ),
            _hdu("AUXDATA", TARGETID=ids[vac_rows], **vac_lines),
        ]
    ).writeto(vac)
    r = seed.uniform(1200, 2200, n)
    concentration = seed.uniform(0.16, 0.55, n)
    outer = r * (1 - concentration)
    flux_w2 = 0.14 * outer + seed.normal(0, 9, n)
    conv = w2_conversion(z, COSMOLOGY, INJECTION.w2_wavelength_micron)
    flux_w2[:n_agn] += 10 ** seed.normal(42.7, 0.18, n_agn) * conv[:n_agn]
    # One WISE-red high-S/N control, and one veto-free signed photometry row.
    flux_w1 = flux_w2 * seed.uniform(0.96, 1.07, n)
    flux_w1[n_agn + 2] = 0.3 * flux_w2[n_agn + 2]
    flux_w1[n_agn + 4] = -2
    g = r * seed.uniform(0.65, 0.89, n)
    z_band = r * seed.uniform(1.12, 1.5, n)
    meta = {
        "TARGETID": ids,
        "TSNR2_BGS": np.full(n, 600.0),
        "BGS_TARGET": np.full(n, 2, dtype=int),
        "FLUX_G": g,
        "FLUX_R": r,
        "FLUX_Z": z_band,
        "FLUX_W1": flux_w1,
        "FLUX_W2": flux_w2,
        **{f"FLUX_IVAR_{b}": np.full(n, 0.25) for b in ("G", "R", "Z", "W1", "W2")},
    }
    for band, total, transmission in zip(
        "GRZ", (g, r, z_band), (0.8, 0.9, 0.95), strict=True
    ):
        meta[f"FIBERFLUX_{band}"] = total * concentration * transmission
        meta[f"MW_TRANSMISSION_{band}"] = np.full(n, transmission)
    # One object has invalid aperture transmission. A bad band makes its
    # host match missing while leaving the original total and ivar intact.
    meta["MW_TRANSMISSION_R"][-2] = 0.0
    fsf_lines = dict.fromkeys(LINE_COLUMNS, np.zeros(n))
    fsf_lines["HBETA_BROAD_FLUX"] = np.zeros(n)
    fsf_lines["HBETA_BROAD_FLUX"][n_agn + 1] = 8.0
    fsf_lines["HBETA_BROAD_FLUX_IVAR"] = np.ones(n)
    fsf_lines["HBETA_BROAD_SIGMA"] = np.full(n, 500.0)
    dn = seed.uniform(1.1, 1.9, n)
    dn[-4] = -1.0
    fits.HDUList(
        [
            fits.PrimaryHDU(),
            _hdu("METADATA", **meta),
            _hdu("SPECPHOT", TARGETID=ids, DN4000=dn),
            _hdu("FASTSPEC", TARGETID=ids, **fsf_lines),
        ]
    ).writeto(fastspec_dir / "fastspec-iron-main-bright.fits")
    bgs_rows = np.arange(n_agn, n)
    # One repeated TARGETID across hemispheres; spatial deduplication can also
    # resolve distinct IDs when supplied closely spaced positions.
    ngc, sgc = bgs_rows[:150], bgs_rows[149:]
    for name, select in (("NGC", ngc), ("SGC", sgc)):
        fits.HDUList(
            [
                fits.PrimaryHDU(),
                _hdu(
                    "BGS",
                    TARGETID=ids[select],
                    RA=ra[select],
                    DEC=dec[select],
                    Z=z[select],
                ),
            ]
        ).writeto(bgs_dir / f"BGS_BRIGHT_{name}_clustering.dat.fits")
    return vac, fastspec_dir, bgs_dir, ids[n_agn:]


def _pool(table, role):
    return SourceTable(table.frame.loc[table.frame.role.eq(role)])


def pipeline_config(noise, fit_config, match):
    """Configure a toy run using kernels already checked on held-out controls."""
    covariates = ("log_l5100_ha", "log10_1pz")
    n_fine, merge_factor = 4, 2
    return lowlum.RunConfig(
        cosmology=COSMOLOGY,
        photometry_convention=noise.photometry_convention,
        luminosity_calibration=None,  # Already calibrated to choose the toy layer.
        mass_calibration=None,
        optical=OPTICAL,
        match=match,
        bands=("w1", "w2"),
        w2_wavelength_micron=INJECTION.w2_wavelength_micron,
        fit=fit_config,
        cells=CELLS,
        ols=OLS,
        ols_value_key="c_hat",
        ols_covariate_keys=covariates,
        ols_group_key="fit_group",
        redshift_covariate_key="log10_1pz",
        bin_value_key="c_resid",
        bin_cell_key="cell",
        bin_group_key="fit_group",
        n_fine=n_fine,
        merge_factor=merge_factor,
        fit_selection_key=None,
        kernels=noise,
        pair=None,
        pairs=None,
        injection=None,
        kernel_config=None,
        null=None,  # The example checks both validation reports before calling run.
        null_roles=(),
        recovery=(),
        linear=None,
        balance=BALANCE,
        balance_bin_keys=("bin_coarse",),
        ppc=validate.PPCConfig(
            truth_modes=(("ha_truth", "none", 0.0),),
            cell_key="cell",
            n_fine=n_fine,
            merge_factor=merge_factor,
            residual_covariate_keys=covariates,
            residual_add_intercept=OLS.add_intercept,
            quantiles=(0.16, 0.84),
            return_seeds=False,
        ),
        ppc_seeds={(LAYERS[0], "ha_truth"): (SEED + 31, SEED + 32)},
        pair_seed=None,
        kernel_seed=None,
        null_seed=None,
        fit_seed=SEED + 1,
        linear_seed=None,
        ols_seed=None,
        balance_seed=SEED + 2,
    )


def run_example(agn, controls, *, max_lr):
    """Work one synthetic luminosity layer; publish only after both gates pass."""
    # Smaller sample and looser toy gates keep the demonstration quick.
    # Use the separate reference settings and validate your own data for science.
    match = replace(MATCH, k=6, dz=0.01)
    fit_config = replace(
        FIT, grid=replace(FIT.grid, main_count=101, tail_step=0.2), n_boot=0, workers=1
    )
    agn = calibration.broad_line_properties(
        agn,
        cosmology=COSMOLOGY,
        luminosity_calibration=LUMINOSITY_CALIBRATION,
        mass_calibration=MASS_CALIBRATION,
    )
    log_l = agn.column("log_l5100_ha")
    layer = LAYERS[0]
    agn = SourceTable(agn.frame.loc[(log_l >= 42.5) & (log_l < 43.0)])
    labels = np.full(len(agn), layer)
    agn = agn.assign(kernel_layer=labels, fit_group=labels)
    target = twins.host_features(
        agn,
        cosmology=COSMOLOGY,
        config=OPTICAL,
        nuclear_log_l5100_key="log_l5100_ha",
    )
    optical_controls = twins.host_features(
        controls,
        cosmology=COSMOLOGY,
        config=OPTICAL,
        nuclear_log_l5100_key=None,
    )
    active = np.isfinite(
        optical_controls.frame[["log_outer_r", "flux_w1", "flux_w2"]]
    ).all(axis=1)
    optical_controls = SourceTable(optical_controls.frame.loc[active])
    ref = _pool(optical_controls, "reference")
    held_raw = _pool(controls, "heldout")
    # The reference can estimate host light for either nonreference pool.
    prepared_kernel = _pool(optical_controls, "kernel")
    candidates = validate.pair_controls(
        target,
        prepared_kernel,
        config=replace(pair_config(ref, match), candidates=12, repeats=4, per_target=3),
        rng=np.random.default_rng(SEED),
    )
    predicted = twins.predict_host(
        target,
        ref,
        config=match,
        bands=("w1", "w2"),
        return_neighbors=False,
    ).sources
    paired = validate.mask_matched_pairs(
        candidates,
        predicted,
        prepared_kernel,
        ref,
        match_config=match,
    )
    log_l = target.column("log_l5100_ha")
    kernel_config = replace(
        KERNEL,
        layers=(layer,),
        photometry_convention="synthetic FITS single aperture correction",
        min_weighted_native=12,
        min_unique_preferred=5,
        min_unique_available=3,
        mixture=replace(KERNEL.mixture, maxiter=300, starts=1),
    )
    noise = kernels.fit_noise_kernels(
        _pool(controls, "kernel"),
        ref,
        paired,
        {layer: log_l},
        cosmology=COSMOLOGY,
        optical_config=OPTICAL,
        match_config=match,
        injection_config=INJECTION,
        kernel_config=kernel_config,
        seed=SEED,
        return_draws=False,
    ).kernels
    noise = kernels.KernelSet.from_dict(noise.to_dict())
    host_null = validate.assess_host_null(
        _pool(optical_controls, "heldout"),
        ref,
        cosmology=COSMOLOGY,
        config=replace(
            NULL,
            match=match,
            n_boot=20,
            max_abs_median=1.0,
            max_abs_rank_correlation=1.1,
            pressure_max_median=1.0,
        ),
        rng=np.random.default_rng(SEED),
    )
    conv = w2_conversion(
        held_raw.column("z"), COSMOLOGY, INJECTION.w2_wavelength_micron
    )
    host_w2 = held_raw.column("flux_w2")
    use = np.isfinite(host_w2) & (host_w2 > 0)
    base_mu = float(np.median(np.log10(host_w2[use] / conv[use])) - 42.75)
    recovery = validate.check_recovery(
        held_raw,
        ref,
        noise,
        luminosities=log_l,
        cosmology=COSMOLOGY,
        optical_config=OPTICAL,
        match_config=match,
        injection_config=INJECTION,
        config=replace(
            recovery_config(layer, base_mu),
            fit=fit_config,
            mu_offsets=(0.0,),
            sigmas=(0.2,),
            max_lr=max_lr,
            upper_margin=0.0,
            max_abs_mu_bias=1.0,
            max_abs_sigma_bias=1.0,
        ),
        seeds=(SEED,),
    )
    result = None
    if host_null.passes and recovery["passes"]:
        config = pipeline_config(noise, fit_config, match)
        result = lowlum.run(agn, controls, config=config)
    return {
        "host_null": host_null,
        "recovery": recovery,
        "run": result,
        "kernels": noise,
    }


def main():
    with TemporaryDirectory(prefix="lowlum-desi-") as directory:
        catalogs = synthetic_catalogs(directory)
        agn, controls = build_tables(
            *catalogs, selection=SELECTION, fiber_convention="observed"
        )
        result = run_example(agn, controls, max_lr=100.0)
    print(
        f"Synthetic host null: {result['host_null'].passes}; "
        f"recovery: {result['recovery']['passes']}"
    )
    run = result["run"]
    if run is not None:
        print(
            run.binned_sources.frame[
                [
                    "source_id",
                    "c_hat",
                    "c_sd",
                    "c_resid",
                    "cell",
                    "bin_fine",
                    "bin_coarse",
                ]
            ].to_string(index=False)
        )
        counts = run.binned_sources.frame.bin_coarse.value_counts().sort_index()
        print(f"Coarse bin counts:\n{counts.to_string()}")
    else:
        print("The example withheld per-source posteriors and bins.")
    return result


if __name__ == "__main__":
    main()
