# Low-luminosity AGN W2 excess ratio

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
| `log_l5100_ha`, `log_mbh` | AGN model and optional mass covariate | The calibration can produce these columns. They are base-10 logs of erg s⁻¹ and solar masses, respectively. |
| `kernel_layer`, `fit_group` | AGN model and `run` | Caller-assigned, nonempty string labels for the noise kernel layer and population fit group. |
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

Configuration records use required keyword fields. Pass an Astropy cosmology
and the analysis settings explicitly. In `RunConfig`, set both calibration
fields to their named values or both to `None` for precomputed inputs. Supply
`None` or empty tuples for optional components as shown in the quickstart.

| Record | Required fields and purpose |
|---|---|
| `OpticalConfig` | `wavelengths_angstrom` (g/r/z), `fnu_power`, `nuclear_scale`, `fiber_fraction`, `outer_fraction`, `max_r_fraction`, `max_4000_fraction`, `nuclear_dn4000`, `dn4000_range`. These specify the point-source spectrum and masking thresholds. Compute `fiber_fraction` and `outer_fraction` from the PSF, seeing and aperture and pass the fractions of point-source light falling inside and outside the aperture, respectively. |
| `MatchConfig` | `features`, `k`, `dz`, `z_slice`, `chunk_size`, `mad_scale`. Reference dispersion is computed before removing masked dimensions; distances use finite active coordinates and a hard redshift window. |
| `PairConfig` | `features`, `feature_scales`, `dz`, `z_slice`, `candidates`, `per_target`, `repeats`. Sampling is without replacement within each repeat. |
| `NullConfig` | Matching settings, support quantile, fractional-residual and rank-correlation limits, pressure subset thresholds, false-positive thresholds, and bootstrap count. |
| `InjectionConfig`, `KernelConfig` | Optical-scatter model, injected luminosities and amplitudes, candidate mixture sizes, exact-mask sample minima and fallback policy, mixture optimizer settings, and seed schedule. |
| `FitConfig` | `ModelGrid`, optimizer bounds and tolerances, initial guesses, coarse start grid, bootstrap count and workers. The population mean is intercept-only. |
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

## Broad emission lines in the optical bands

The point-source model behind `nuclear_log_l5100_key` is a pure power-law
continuum. When a broad emission line redshifts into one of the optical
bands (for example broad Hα into z, or broad Hβ and [O III]λ5007 into r
near z ≈ 0.3 for DECam-like filters), the continuum alone underestimates
the nuclear light in that band. Convert measured line fluxes to per-band
equivalent fluxes and pass them explicitly.

`qsokit.sed.photon.line_band_fnu_nmgy(flux, rest_wavelength_angstrom, z, kernel)`
returns the AB-equivalent flat Fν in nanomaggies that would produce the same
line counts in a photon-counting band:
`<Fν> = F_line λ_obs R(λ_obs) / (c ∫ R dλ/λ)` with `λ_obs = λ_rest (1 + z)`.
`flux` is the observed integrated line flux in erg s⁻¹ cm⁻², in the same
extinction convention as the band photometry. `kernel` is a `PhotonKernel`
such as `decam_grz_kernels()`, `bass_g_kernel()`, `bass_r_kernel()` or
`mzls_z_kernel()` from `qsokit.sed.photon`; the response is the packaged
total throughput, and outside it the result is exactly zero. `flux` and `z`
broadcast against each other.

Pass the converted columns to `host_features` and the converted arrays to
`inject_nuclei`:

```python
from qsokit.sed.photon import decam_grz_kernels, line_band_fnu_nmgy

_, r_kernel, z_kernel = decam_grz_kernels()
agn = agn.assign(
    ha_nmgy_z=line_band_fnu_nmgy(agn.column("ha_flux"), 6563.0, agn.column("z"), z_kernel),
    hb_nmgy_r=line_band_fnu_nmgy(agn.column("hb_flux"), 4861.0, agn.column("z"), r_kernel),
)
features = twins.host_features(
    agn,
    cosmology=cosmo,
    config=optical,
    nuclear_log_l5100_key="log_l5100_ha",
    nuclear_line_flux_keys={"z": "ha_nmgy_z", "r": "hb_nmgy_r"},
)
```

Conventions:

- Line fluxes add to the continuum for outer-flux and concentration
  subtraction. `nuclear_scale` and the injection recovery scatter apply to
  the continuum only; the line component is treated as known.
- The D4000 nuclear fraction uses the continuum only, since the lines are
  not near 4000 Å. The host 4000 Å continuum estimate still interpolates the
  observed fiber fluxes, so line light in r shifts that estimate slightly.
- In `inject_nuclei`, `nuclear_line_flux` maps g/r/z band names to scalars or
  arrays in control row order, and `true_amplitude_r` then includes the line
  contribution. Draw injected line fluxes from the target sample's empirical
  line distribution (a caller choice, like the luminosity draws).
- Omitting the new arguments reproduces the continuum-only behavior exactly.

## Public API

All routines operate in memory. A caller can serialize the returned tables
and reports with the standard table and I/O utilities.

| Module | Signature | Result |
|---|---|---|
| `lowlum` | `run(agn, controls, *, config)` | `RunResult` with host excess, kernel and validation reports, posteriors, OLS residuals, stratified bins, balance and PPC summaries. |
| `calibration` | `broad_line_properties(agn, *, cosmology, luminosity_calibration, mass_calibration)` | Source table with line luminosity, Hα-based optical luminosity, and broad-line mass. Pass `gh05_ha` and `gh05_ha_virial` for the named Greene–Ho calibrations. The luminosity proxy assumes the broad component dominates the Hα line. |
| `twins` | `host_features(sources, *, cosmology, config, nuclear_log_l5100_key, nuclear_line_flux_keys=None)` | Source table with outer flux/colours, host concentration, D4000, mask flags, and estimated nuclear r flux. Pass explicit `None` for pure galaxies. Optional per-band line flux columns (nanomaggies) add to the continuum; see [broad emission lines](#broad-emission-lines-in-the-optical-bands). |
| `twins` | `predict_host(targets, reference, *, config, bands, return_neighbors)` | `HostPrediction` with aligned per-source values and, when requested, ordered neighbour IDs. Targets and reference are prepared by `host_features`. Use `bands=()` for distances only; when `bands` is nonempty, every reference row must have finite fluxes in the requested bands. |
| `validate` | `pair_controls(targets, controls, *, config, rng)`, `mask_matched_pairs(pairs, targets, controls, reference, *, match_config)` | Optical pairing keyed by IDs and optional filtering to controls with finite WISE scores under each target's exact mask. |
| `validate` | `assess_host_null(controls, reference, *, cosmology, config, rng)` | Null, support and pressure report on prepared optical features. |
| `validate` | `inject_nuclei(controls, reference, *, log_l5100, c_true, recovery_log_l5100, cosmology, optical_config, match_config, config, rng, nuclear_line_flux=None)` | Injected truth and recovered residuals, uncertainties and masks. Optional per-band line fluxes (nanomaggies) add to the injected and recovered continuum. |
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
a mapping from fit-group names to `GroupFit` records. Per-source `fit_status`
values are `ok` (finite posterior moments computed), `missing_input`
(unusable flux, uncertainty, or luminosity conversion), `zero_amplitude`
(model at the explicit `A=0` boundary, where log-ratio moments are undefined),
and `no_support` (finite inputs whose prior bin mass times kernel density
underflows to zero on the model grid, leaving posterior moments `NaN`).
The `missing_input` flag matches `fit_status == "missing_input"`. A finite
input in a layer/mask with no kernel raises an error.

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

Use `validate.assess_balance` for covariate balance and bin-shift matrices.
Use `validate.posterior_predictive` for real-noise bin recovery, with optional
OLS residual projection of both simulated truth and posterior.

## Quickstart

With qsokit installed, run the complete synthetic example from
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
4. For a passing layer, `run` uses the checked kernels with the signed
   W2 residual, its total uncertainty, and the W2 luminosity-to-flux
   conversion. It fits the population, computes per-source posteriors,
   bins the OLS residuals within host cells, and evaluates balance and
   posterior-predictive bin recovery.

The example uses small synthetic samples and toy gates. The input adapter
and reference configuration cover the local DESI DR1 files. [DESI input adapter](../../examples/lowlum_desi/README.md)
A shorter [optical twins example](../../examples/lowlum_twins.py) runs
stage 1 on in-memory data.

### End-to-end pipeline and bins

The script constructs a complete `RunConfig` in `pipeline_config`. Once
the caller has selected a validated layer, run it with the calibrated,
labelled AGN table and role-labelled controls.

```python
from qsokit import lowlum

result = lowlum.run(agn, controls, config=config)
print(result.binned_sources.frame[["source_id", "c_hat", "bin_fine", "bin_coarse"]])
print(result.balance.by_bin_key["bin_coarse"]["top_minus_bottom"])
```

The example passes validated, prebuilt kernels via `config.kernels`.
To build kernels within `run`, supply injection and kernel settings and
either a pairing configuration or a prepared `pairs` table. For exact-mask
filtering, pass the pairs returned by `mask_matched_pairs`. `run` verifies
that `RunConfig.photometry_convention` matches `KernelSet.photometry_convention`
(for prebuilt kernels) or `KernelConfig.photometry_convention` (when building
kernels internally) and raises `ContractError` on a mismatch. When building
kernels internally, optical luminosity draws use all finite `log_l5100_ha`
values in each `kernel_layer` before `fit_selection_key` is applied; to build
kernels from only an approved subset, slice the AGN table before calling `run`
or call `fit_noise_kernels` directly with explicit luminosity arrays. Optional
null and recovery checks return reports; when `null` is enabled, rows with
non-finite neighbour distance or missing mask support threshold retain `<NA>`
in the nullable boolean `outside_support` column. `run` fits and bins the
selected inputs regardless of report pass flags, so apply layer-level gates
before publishing outputs. Use preselected AGN rows or `fit_selection_key` to
restrict the fit to approved inputs. Within that selection, `eligible_bin` is
set from `fit_status == "ok"`.

To run the binning stages directly, the following example supplies eight
synthetic posterior means. Add `examples/lowlum_desi` to the Python import
path from the repository root to reuse its toy configuration records.

```python
import numpy as np
import pandas as pd
from quickstart import BALANCE, CELLS, OLS

from qsokit.lowlum import bins, validate
from qsokit.table import SourceTable

sources = SourceTable(
    pd.DataFrame(
        {
            "source_id": [f"ext:toy{i}" for i in range(8)],
            "fit_group": "toy",
            "eligible_bin": True,
            "log_outer_r_lum": np.linspace(42.7, 43.4, 8),
            "c_hat": [-0.30, -0.16, -0.32, -0.04, 0.08, -0.10, 0.31, 0.20],
        }
    )
)
cells = bins.make_cells(sources, config=CELLS)
residuals = bins.residualize(
    cells,
    value_key="c_hat",
    covariate_keys=("log_outer_r_lum",),
    group_key="fit_group",
    config=OLS,
    rng=None,
)
binned = bins.assign_bins(
    residuals.sources,
    value_key="c_resid",
    cell_key="cell",
    group_key="fit_group",
    n_fine=4,
    merge_factor=2,
    eligible_key="eligible_bin",
)
balance = validate.assess_balance(
    binned,
    bin_keys=("bin_coarse",),
    config=BALANCE,
    rng=np.random.default_rng(42),
)
print(balance.by_bin_key["bin_coarse"]["top_minus_bottom"])
```
