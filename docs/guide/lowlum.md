# Low-luminosity AGN W2 excess ratio

The calibration, host estimator, noise kernels, population model,
held-out checks, stratified binning, balance/PPC diagnostics, and
in-memory `run` orchestrator are available.

The quantity used for ranking is
`c = log10[ν Lν(W2 excess) / L5100(Hα)]`, with W2 evaluated in the observed
band. It is a hot-dust covering-factor proxy for ranking within a sample.
Its zero point cannot be interchanged with the integrated 1–3 µm dust CF.
The W2 excess can also include warm dust.

## The two input tables

Provide one AGN table and one pure-galaxy control table from the same survey
and selection regime. Each is a [SourceTable](sources.md), with one row per
physical source, a unique canonical `source_id`, and no shared ID between
the tables. IDs beginning with `ext:` are supported. Deduplication, sample
cuts, control-pool purity, catalog downloads, angular cross-matches and
survey-specific photometry conversions belong in the caller or an example.

| Columns | Required for | Units and meaning |
|---|---|---|
| `source_id`, `z` | Both | Canonical source ID; finite, positive redshift. Selection bounds are caller choices. |
| `flux_g`, `flux_r`, `flux_z` | Both | Already corrected total flux in AB-equivalent nanomaggies. |
| `fiber_flux_g`, `fiber_flux_r`, `fiber_flux_z` | Both | Already corrected aperture flux in the same units and filter system. Both tables must use the same aperture definition. |
| `flux_w1`, `flux_w2`, `ivar_w1`, `ivar_w2` | Both for the full workflow | Already corrected signed linear flux and statistical inverse variance in AB-equivalent nanomaggies and nanomaggies⁻². Convert Vega-scaled flux and errors before entry. Preserve negative flux. |
| `dn4000` | Optional on either table | Dimensionless narrow D4000 index. A missing value masks this coordinate. Concentration is derived from total and aperture r flux. |
| `ha_flux`, `ha_fwhm` | AGN line calibration | Broad Hα flux in erg s⁻¹ cm⁻² and FWHM in km s⁻¹. Supply finite positive measurements, or provide precomputed luminosity/mass columns. |
| `log_l5100_ha`, `log_mbh` | AGN model and bins | The calibration can produce these columns. They are base-10 logs of erg s⁻¹ and solar masses, respectively. |
| `hb_flux`, `hb_snr` | AGN decrement cells | Broad Hβ in the same flux units as Hα and its signed signal-to-noise ratio. Missing, invalid, or low-significance Hβ is assigned to the nondetection cell. |
| `role` | Controls for `run` | Exactly `reference`, `kernel`, or `heldout`. Assign disjoint roles by physical source before pairing or injection. |
| `ra`, `dec` | Optional metadata | ICRS degrees. The core estimator does not match on sky position. |

The caller declares the Galactic-extinction convention for the entire input.
The package expects the corrected totals, aperture fluxes, and inverse
variances in that convention. Its numerical routines do not read transmission
columns or apply Galactic extinction. The linked DESI example specifies
the single-correction convention. Its kernels and bin quality have not
been independently validated. [DESI example](../../examples/lowlum_desi/README.md)

## Configuration

Configuration records use required keyword fields. Pass a named calibration,
an Astropy cosmology and the analysis settings explicitly. Stage-specific
configuration fields listed here are draft contracts for the corresponding
implementation stage.

| Record | Required fields and purpose |
|---|---|
| `OpticalConfig` | `wavelengths_angstrom` (g/r/z), `fnu_power`, `nuclear_scale`, `fiber_fraction`, `outer_fraction`, `max_r_fraction`, `max_4000_fraction`, `nuclear_dn4000`, `dn4000_range`. These specify the point-source spectrum and masking thresholds. Compute `fiber_fraction` and `outer_fraction` from the PSF, seeing and aperture and pass the fractions of point-source light falling inside and outside the aperture, respectively. |
| `MatchConfig` | `features`, `k`, `dz`, `z_slice`, `chunk_size`, `mad_scale`. Reference dispersion is computed before removing masked dimensions; distances use finite active coordinates and a hard redshift window. |
| `PairConfig` | `features`, `feature_scales`, `dz`, `z_slice`, `candidates`, `per_target`, `repeats`. Sampling is without replacement within each repeat. |
| `NullConfig` | Matching settings, support quantile, fractional-residual and rank-correlation limits, pressure subset thresholds, false-positive thresholds, and bootstrap count. |
| `InjectionConfig`, `KernelConfig` | Optical-scatter model, injected luminosities and amplitudes, candidate mixture sizes, exact-mask sample minima and fallback policy, mixture optimizer settings, and seed schedule. |
| `FitConfig` | `ModelGrid`, optimizer bounds and tolerances, initial guesses, coarse start grid, bootstrap count and workers. The first version uses an intercept-only population mean. |
| `ProfileConfig`, `RecoveryConfig` | Profile search, A=0 starts, input layer, injection grid, random streams and validation gates. |
| `LinearConfig` | Trimming fraction, inverse-variance weight cap, optional additive zero-point convention and bootstrap count. |
| `CellConfig`, `OLSConfig`, `BalanceConfig` | Fit-group key, host/decrement columns, Hβ detection threshold, host/decrement cell counts, optional host stratification of undetected rows and missing-host cells, regression design and pairs-bootstrap settings, balance metrics and bin-shift pairs. |
| `PPCConfig` | Truth conventions (`none`, `additive`, `variance_conserving` with explicit EW scatter), cell key, fine/coarse bin settings, optional OLS covariate projection, and summary quantiles. The caller supplies per-group/mode seeds. |
| `RunConfig` | All component configurations, cosmology, calibrations, Galactic-extinction convention label, optional prebuilt kernels or kernel-build configs, and independent random seeds. |

Reference settings for a worked example may use 30 twins, a redshift
window of ±0.005, a pure-control median fractional residual of at most
0.03 in magnitude and residual rank correlations below 0.10 in magnitude.
A held-out zero-amplitude check can use LR < 4 and a 95% upper limit on μ
at least 1.5 dex below the injection reference. Treat these as example
inputs for validation, with no package defaults. Build kernels from your own
controls after the same optical nuclear injection and masking used in
recovery. Withhold per-source results in layers where the configured gates
fail. Numerical convergence alone does not establish that a gate has passed.

## Public API and planned pipeline stages

All routines operate in memory. A caller can serialize the returned tables
and reports with the standard table and I/O utilities.

| Module | Signature | Result |
|---|---|---|
| `lowlum` | `run(agn, controls, *, config)` | `RunResult` with host excess, kernel and validation reports, posteriors, OLS residuals, stratified bins, balance and PPC summaries. |
| `calibration` | `broad_line_properties(agn, *, cosmology, luminosity_calibration, mass_calibration)` | Source table with line luminosity, Hα-based optical luminosity, and broad-line mass. Pass `gh05_ha` and `gh05_ha_virial` for the named Greene–Ho calibrations. The luminosity proxy assumes the broad component dominates the Hα line. |
| `twins` | `host_features(sources, *, cosmology, config, nuclear_log_l5100_key)` | Source table with outer flux/colours, host concentration, D4000, mask flags, and estimated nuclear r flux. Pass explicit `None` for pure galaxies. |
| `twins` | `predict_host(targets, reference, *, config, bands, return_neighbors)` | `HostPrediction` with aligned per-source values and, when requested, ordered neighbour IDs. Targets and reference are prepared by `host_features`. Use `bands=()` for distances only. |
| `validate` | `pair_controls(targets, controls, *, config, rng)`, `assess_host_null(controls, reference, *, cosmology, config, rng)` | Optical pairing keyed by IDs, or a null/support/pressure report. |
| `validate` | `inject_nuclei(controls, reference, *, log_l5100, c_true, recovery_log_l5100, cosmology, optical_config, match_config, config, rng)` | Injected truth and recovered residuals, uncertainties and masks. |
| `kernels` | `fit_noise_kernels(controls, reference, pairs, luminosity_by_layer, *, cosmology, optical_config, match_config, injection_config, kernel_config, seed, return_draws)` | Serializable mixture parameters and availability keyed by kernel layer and mask. |
| `model` | `fit_population(inputs, kernels, *, config, rng)`, `posterior(inputs, kernels, fit, *, grid)` | Fit and uncertainty by group, then aligned `c_hat`, `c_sd`, `lambda_info` and per-source status. |
| `model` | `linear_summary(inputs, *, config, rng)` | Signed luminosity ratios, optional zero-point subtraction and bootstrap intervals. |
| `validate` | `check_recovery(heldout, reference, kernels, *, luminosities, cosmology, optical_config, match_config, injection_config, config, seeds)` | Zero-amplitude and injection outcomes on physically independent controls. |
| `bins` | `make_cells(sources, *, config)`, `add_redshift_covariate(sources, *, z_key, out_key)`, `residualize(sources, *, value_key, covariate_keys, group_key, config, rng)` | Host or host-by-decrement cells (with optional host stratification of undetected sources and missing-host cells), explicit `log10(1 + z)` covariate, and per-group OLS residuals with pairs-bootstrap intervals and orthogonality diagnostics. |
| `bins` | `assign_bins(sources, *, value_key, cell_key, group_key, n_fine, merge_factor, eligible_key)` | Fine 1-based equal-n bins within each group and cell via `qsokit.binning.bin_equal_n`, adjacent merged coarse bins, and per-group nullable bin columns. |
| `validate` | `assess_balance(sources, *, bin_keys, config, rng)`, `compare_bin_assignments(table_a, table_b, *, key_a, key_b)`, `posterior_predictive(inputs, kernels, fit, cells, *, fit_config, ppc_config, seeds)` | Per-bin covariate medians/rates with top-minus-bottom bootstrap intervals, ID-aligned bin-shift matrices, and real-noise PPC rank, classification, calibration, and span-retention summaries. |

Twin matching scales each neighbour's flux by the target-to-neighbour outer
r flux ratio. The median scaled flux estimates the host, and the scaled
median absolute deviation describes its uncertainty. The per-band output
includes `host_*`, `sigma_host_*`, `excess_*`, `sigma_tot_*`, `s_*` and
`f_*`. A match also includes the kth distance and bit mask (1 for masked
concentration, 2 for masked D4000). Invalid outer flux and insufficient
neighbour support leave the relevant estimates missing; the output retains
the input source. Omit D4000 from the matching configuration if it is
unavailable throughout the reference table. In a tie, supply the same
reference order to reproduce the neighbour query. Bin ties use the source order in the respective cell.

The signed residual and its total error go into the population likelihood,
including measurements below detection threshold. Separate `kernel_layer`
and `fit_group` identifiers allow a group to use several sublayer kernels
with one population prior. Valid sources require their own layer/mask
kernel. Build these kernels in the declared photometry convention, and keep
the held-out validation role separate by physical identity.

### Pairing, building kernels and fitting

Use prepared optical features for `pair_controls`. Its result records
`(target_source_id, replicate, draw)`, `control_source_id` and
`kernel_layer`. Select the pair rows belonging to the `kernel` pool before
fitting. With `mask_matched_pairs`, you can also require finite W1 and W2
scores under each target's exact mask. Keep the physical-source order in
all pools to reproduce random assignments and tied neighbour matches.

Pass the original corrected photometry to `inject_nuclei` and
`fit_noise_kernels`. The reference pool uses prepared host features.
Injection accepts scalars or vectors in control row order. A negative
infinite `c_true` represents exactly zero thermal amplitude, while a finite
`log_l5100` still injects an optical nucleus. Pass
`recovery_log_l5100=None` to use the injected optical luminosity as the
center of the configured recovery error.

Access the fitted distributions as `kernel_fit.kernels`. Save and load
them with `KernelSet.to_dict()` and `KernelSet.from_dict()`. An unavailable
mask is recorded with an empty parameter tuple and sample counts. Supply
explicit photometry provenance in `KernelConfig`; apply kernels only to
inputs with the same photometric convention. With `return_draws=True`,
the build also returns physical-source draws and their multiplicities for
audit. The draw tables can be large.

Pass the kernel set to `fit_population` and `posterior`. The fit retains
per-source log likelihoods for both the fitted population and zero
thermal amplitude. For fixed fitted parameters, `posterior` also accepts
a mapping from fit-group names to `GroupFit` records. The
`missing_input` flag identifies rows with unusable flux, uncertainty or
luminosity conversion. A finite input in a layer/mask with no kernel raises
an error. The `zero_amplitude` posterior status represents a model at
exactly zero amplitude, where log-ratio moments are undefined.

Supply an independent `heldout` pool to `check_recovery` with the same
photometry and analysis conventions, one kernel layer at a time. Its
configuration controls the amplitude-zero comparison, profile search,
truth grid and gate thresholds. Pass those thresholds explicitly before
evaluating the held-out sample.

### Stratified cells, OLS residuals, binning and `run`

Use `bins.make_cells` to assign equal-n host strata (or host-by-decrement
cells when `n_decrement` is set) within each fit group. Set
`stratify_undetected_by_host=True` to subdivide Hβ-undetected rows by host
luminosity rather than placing them in a single cell, and set
`host_missing_cell=True` to isolate rows with missing host luminosity into a
dedicated per-group cell without dropping them.

Use `bins.residualize` to fit per-group unweighted OLS via
`np.linalg.lstsq(..., rcond=None)`. Non-finite inputs or rank-deficient
designs on eligible rows raise `ContractError`. Construct transformed
covariates explicitly before fitting (for example with
`bins.add_redshift_covariate`).

Use `bins.assign_bins` to assign 1-based equal-n fine bins within each cell
using `qsokit.binning.bin_equal_n`, merge adjacent fine bins into coarse
bins (`(fine - 1) // merge_factor + 1`), and retain nullable `<NA>` on
ineligible rows. When `group_key` is provided, `bin_fine` and `bin_coarse`
carry the cross-group union of like-numbered bins, while `bin_fine_<group>`
and `bin_coarse_<group>` isolate each individual group.

Use `validate.assess_balance` and `validate.posterior_predictive` to audit
covariate balance, bin-shift confusion matrices, and real-noise bin recovery
(including optional OLS residual projection of both simulated truth and
posterior). For end-to-end in-memory execution, pass an AGN table, a
role-labelled control table, and a complete `RunConfig` to `lowlum.run`.

## Quickstart

With qsokit installed, run the complete synthetic stage 1–2 example from
the repository root.

```bash
python examples/lowlum_desi/quickstart.py
```

The [script](../../examples/lowlum_desi/quickstart.py) creates local DESI-like
FITS tables and traces one optical-luminosity layer through these calls:

1. `broad_line_properties` derives the Hα-based optical luminosity. Use
   `host_features` on each table. Pass the optical luminosity key for
   AGN and `None` for pure galaxies.
2. `predict_host` uses only `reference` galaxies for host twins.
   `pair_controls` and `mask_matched_pairs` create eligible physical
   control pairs for `fit_noise_kernels`. Pass the original corrected
   photometry for the `kernel` pool and an optical luminosity distribution
   per layer. Construct the kernels from your own data and retain their
   layer and mask metadata.
3. Run `assess_host_null` and `check_recovery` on independent
   `heldout` galaxies. Check the ordinary and pressure null, zero thermal
   amplitude, and recovery over the registered injection grid. A layer
   that fails its applicable gates is withheld from per-source reporting.
4. For a passing layer, pass the signed `excess_w2` as `delta_w2`,
   together with `sigma_tot_w2`, `conv_w2`, the optical luminosity,
   `kernel_layer`, `fit_group`, and `match_mask` to `fit_population`.
   Use `posterior` for `c_hat`, `c_sd`, and `lambda_info`. W2 excess
   ratio `c` is a ranking proxy within the analyzed sample.

The example uses small synthetic samples and toy gates. The input adapter
and reference configuration cover the local DESI DR1 files. [DESI input adapter](../../examples/lowlum_desi/README.md)
A shorter [optical twins example](../../examples/lowlum_twins.py) runs
stage 1 on in-memory data.

### End-to-end pipeline and bins

The `run` and `bins` quickstart examples will be added with the
integrated pipeline and binning API.
