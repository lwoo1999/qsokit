# DESI DR1 W2 excess-ratio example

Run the synthetic workflow from the repository root with qsokit installed.

```bash
python examples/lowlum_desi/quickstart.py
```

It creates small local FITS tables, runs the same adapter described below,
builds its own kernels, and evaluates its independent held-out controls.
For a passing layer, it calls `lowlum.run` with the validated kernels,
prints posteriors and host-stratified residual bins, and returns bin balance
and posterior-predictive reports. The reduced sample, fit grid and
gate values in this demonstration are for the synthetic dataset. Use the
reference settings as an explicit starting point for real data.

## Prepare a local DESI sample

Supply the DR1 AGN/Galaxy Classification VAC file containing `AGNCAT` and
`AUXDATA`, a directory containing the FastSpecFit `fastspec-*.fits[.gz]`
catalogs, and a directory containing both
`BGS_BRIGHT_NGC_clustering.dat.fits` and
`BGS_BRIGHT_SGC_clustering.dat.fits`. [AGN/Galaxy VAC](https://data.desi.lbl.gov/doc/releases/dr1/vac/agngal/) · [FastSpecFit data model](https://fastspecfit.readthedocs.io/en/3.0.0/fastspec.html) · [BGS clustering file model](https://desidatamodel.readthedocs.io/en/stable/DESI_ROOT/survey/catalogs/RELEASE/LSS/SPECPROD/LSScats/VERSION/data_clustering.html)

```bash
python examples/lowlum_desi/prepare.py \
  --vac /path/to/agnqso_desi.fits \
  --fastspec-dir /path/to/fastspecfit/catalogs \
  --bgs-dir /path/to/clustering \
  --fiber-convention observed \
  --out ./desi-lowlum-inputs
```

- The AGN table uses finite, positive broad Hα measurements from the VAC.
  It carries Hα flux in `erg s⁻¹ cm⁻²`, Hα FWHM in km/s, and broad Hβ flux and
  signed significance for downstream use. The low-redshift and broad-line
  cuts are set in [reference_config.py](reference_config.py).
- The control table takes BGS Bright galaxies with a successful VAC
  redshift. It excludes broad-line candidates, Redrock and QuasarNet QSO
  classifications, the VAC Mg II, BPT and broad-line flags, the optical
  [Ne V] AGN flag, and FastSpecFit Balmer broad-line and WISE-color vetoes.
  You can further restrict the pool with `--pure-ids`, a CSV with a
  `TARGETID` column. Apply additional survey or sample purity criteria there. [VAC bit definitions](https://data.desi.lbl.gov/doc/releases/dr1/vac/agnqso/)
- Objects are joined by numeric `TARGETID`. Sky deduplication within
  1 arcsec keeps the highest `TSNR2_BGS` first, with `TARGETID` as the
  tie breaker. Controls close to vetoed VAC or FastSpecFit objects are
  excluded. Keep the same region definitions and deduplication policy
  when extending the sample.
- Physical sources are split after deduplication. Even numeric IDs provide
  `reference`. Among odd IDs, hash bit 0 selects the validation pool when
  set. Hash bit 1 assigns that pool to `kernel` (clear) or `heldout` (set).
  The other odd IDs are left out of the exported pools. Repeatability
  depends on the same numeric ID and pandas hash implementation.
- This adapter uses FastSpecFit's corrected total fluxes in optical and
  WISE bands and their corresponding inverse variances as supplied.
  With `--fiber-convention observed`, it divides the optical
  `FIBERFLUX_*` by `MW_TRANSMISSION_*` once. An invalid transmission
  leaves the corresponding aperture flux missing. The FastSpecFit change
  log documents a later fix that applied the aperture correction to
  output metadata. Use `--fiber-convention corrected` for metadata
  verified to already contain corrected fiber flux. Both paths preserve
  signed total fluxes and leave total-flux inverse variances unchanged. [FastSpecFit change log](https://fastspecfit.readthedocs.io/en/stable/changes.html)

The command writes `agn.parquet` and `controls.parquet` to a new directory
and reads only the requested columns from local files. Read each output
into a `SourceTable` for the [workflow](../../docs/guide/lowlum.md). The reference
configuration keeps sample cuts, units, matching/PSF assumptions,
optimizer settings and validation thresholds separate from the package
API. The single-correction convention's kernels and bin quality have
not been independently validated. Build your own kernels and evaluate
your own held-out controls before reporting per-source values.


## Reference settings

The settings file groups the choices by source. The numerical settings come
from a worked DESI analysis. The photometry convention follows the adapter
above, so redo the validations with the resulting tables before interpreting
any posteriors.

| Settings | Meaning and provenance |
|---|---|
| `SELECTION` | DESI redshift, broad-line significance and widths, WISE significance and Vega color, and angular deduplication radius. These are sample-selection choices. |
| `COSMOLOGY`, calibration keys | Flat ΛCDM distance convention plus the named literature calibrations. |
| `OPTICAL` | Effective g/r/z wavelengths, assumed nuclear spectral slope and scale, aperture/PSF fractions, D4000 range and nuclear value, and dilution limits for masking. |
| `MATCH`, pairing | Optical coordinates, neighbor count, redshift window and tree slice, batching, robust MAD scale, and repeat/draw/candidate counts. Pairing scales come from your own reference data. |
| `NULL`, `INJECTION` | Optical proxy and correlation controls, zero and pressure thresholds, support quantile and bootstrap interval, mock nuclear amplitude scatter, nominal WISE color and band wavelengths. |
| `KERNEL`, `SEED` | Sublayer and mask support minima, BIC candidate mixtures, Student-t floors, optimizer starts/tolerances, and reproducible seed offsets. |
| `FIT`, `PROFILE`, `LINEAR` | Gaussian integration grid and parameter bounds, optimizer starts/tolerances, bootstrap settings, A=0 profile search and confidence threshold, and linear-estimator trimming/weight choices. |
| Recovery settings | Independent held-out sample size, truth-grid offsets and scatter, random streams, and the LR, upper-limit and injection-bias gates. Estimate the injection-grid center from your own held-out hosts. |

The reference population fit uses one group for `42.5–43` and another for
`≥43`, with separate `43–43.5` and `≥43.5` noise kernels in the latter
group. Apply the validation gates to each constituent sublayer before
reporting any of its sources.
