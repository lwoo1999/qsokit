# qsokit

Shared methods for quasar survey analyses. The code ran in production in an
analysis pipeline before it was split out, so that each analysis repository
keeps only its own science.

The package holds methods, published calibrations and instrument constants.
Analysis choices (cosmology, sample cuts, redshift ranges, bin counts, bootstrap
and MCMC settings, stamp sizes) stay in the analysis repository and are passed
in as keyword arguments. There are no data paths in this package.

**Documentation / 文档：** [docs/guide/](docs/guide/README.md) — install, quickstart,
source IDs, photometry table format, W3/W4 forced photometry, SED model, output
columns and status codes, and the low-luminosity AGN W2 excess-ratio workflow
([docs/guide/lowlum.md](docs/guide/lowlum.md)). Runnable scripts: [examples/](examples/README.md).

## Quickstart: fit your own sources

Give a CSV with `name, ra, dec, z` (degrees), or provide canonical
`source_id` values yourself. `ext:<name>` gives caller-owned identities.
The example below fetches the nearest primary LS DR9 rows, builds signed-flux
photometry and writes CF results. **Cosmology is required**: Planck15 here is
an example choice, not a package default. Inspect `status` and `success`;
an optimizer result is not a scientific sample-quality acceptance.

自带 `name, ra, dec, z` 的 CSV 即可（坐标单位度），也可直接提供规范
`source_id`。下面从 LS DR9 最近主源测光一路到 CF 表；`cosmo` 必须显式传入，
这里的 Planck15 只是示例选择，不是包默认值。请检查 `status`、
`success`，拟合成功不等于通过科学样本质量门。

```python
import pandas as pd
from astropy.cosmology import Planck15  # example choice; pass your own
from qsokit.ids import SourceId
from qsokit.catalogs.ls_dr9_tap import query_ls_dr9
from qsokit.sed.ls_photometry import ls_dr9_photometry
from qsokit.sed.fit import fit_sources

if __name__ == "__main__":  # required for macOS spawn workers
    sources = pd.read_csv("examples/data/sources.csv", dtype={"name": str})
    sources["source_id"] = [str(SourceId.ext(n)) for n in sources["name"]]
    photometry = ls_dr9_photometry(query_ls_dr9(sources))
    cf = fit_sources(sources, photometry, cosmo=Planck15, out_dir="my-sed")
    cf.to_csv("my-sed/cf.csv", index=False)
```

LS W3 is censored at 3σ without replacing signed fluxes. **LS W4 is excluded
by default** (approximately 40% higher than AllWISE). You can replace it with
our forced photometry; see [example 03](examples/03_w34_forced_photometry.py)
and the [calibration status](src/qsokit/assets/w34/README.md). Its W4
calibration is provisional, not universally validated for faint/different
fields. No W3 image-photometry calibration factor is packaged.

W3 使用 3σ 截断并保留原始带符号通量；LS W4 已知比 AllWISE 高约 40%，
默认不用，可按示例 03 接入强制测光。W4 定标仍为 provisional，对更暗或
不同天区不能直接假定适用；W3 图像测光没有随包的定标因子。
自带测光、完整交换格式、运行方式及限制见 [examples/README.md](examples/README.md)。
SED workers use spawn on macOS and fork on other platforms; put script
execution under the main guard above, and use pickleable module-level custom
worker callables. `n_workers=None` uses at most four available cores.


| Module | Contents |
|---|---|
| `qsokit.errors` | `QsoKitError`, `ContractError`, `AlignmentError` |
| `qsokit.ids` | `SourceId` (`sdss:plate-mjd-fiber`, `desi:targetid`, `ext:name`), `as_source_id` |
| `qsokit.table` | `SourceTable`, `FitTable` (`ALLOWED_FIT_IDS` hook), `assert_aligned`, `scatter_fit_columns` |
| `qsokit.binning` | `bin_equal_n`: mask first, then bin |
| `qsokit.constants` | Units, literature calibrations, survey zero points, aperture corrections |
| `qsokit.physics.extinction` | Extinction curves |
| `qsokit.catalogs` | Catalog readers (`io`, `match`, SDSS, DESI, AllWISE, LS DR9, radio) and photometry rows |
| `qsokit.sed` | SED models and filters, photometry preparation, linear and parallel fitting, censoring, model contract hashes |
| `qsokit.spectra` | Spectrum reading, Fe II, continuum, Gaussian lines, composites, coverage |
| `qsokit.cf` | Covering factor |
| `qsokit.fir` | FIR stamp stacking, estimators, footprints, injection tests, MBB fitting |
| `qsokit.wise` | unWISE photometry, stacks and their calibration, tiles, W3/W4 forced photometry |
| `qsokit.hashing` | `file_sha256`, `canonical_dumps`, `sha256_obj` |
| `qsokit.parallel` | CPU affinity capture/restore, BLAS caps, `fork_pool`, `worker_affinity_report`, spawn pool helpers |
| `qsokit.io` | `chunk_bounds`, `write_parquet_atomic`, `write_json_atomic`, `write_text_atomic` |
| `qsokit.rundir` | `RunDir` with subclass hooks (`config_metadata`, `strict_counts_default`) |
| `qsokit.paths` | `ProjectPaths`: project root, `data/`, `configs/` YAML with example fallback |

Dust models, filter response curves and Fe II templates ship under
`qsokit/assets/`; their sha256 values are locked in the tests.

## Install

As a dependency (private repository; needs collaborator access and an SSH key):

```bash
uv add "qsokit @ git+ssh://git@github.com/lwoo1999/qsokit@v0.6.0"
# or over HTTPS after `gh auth login`:
uv add "qsokit @ git+https://github.com/lwoo1999/qsokit@v0.6.0"
```

For development:

```bash
git clone git@github.com:lwoo1999/qsokit.git && cd qsokit
uv venv .venv && uv pip install -e ".[dev]"
./.venv/bin/python -m pytest -q
```

Python 3.11 or newer. The MCMC line fit in `qsokit.spectra.lines` needs the
`mcmc` extra (`uv pip install -e ".[dev,mcmc]"`).

The tests are offline. Golden-output tests lock the numerical behaviour
that was verified against the production code. `QSOKIT_NETWORK_TESTS=1` enables the single network smoke
test. See [docs/guide/install.md](docs/guide/install.md).

## Process pools

`qsokit.parallel.worker_pool` forks on Linux and spawns on macOS, where forking
after the system BLAS loads is unsafe. On Linux it is `fork_pool`, which:

1. Records the parent's CPU mask.
2. Caps BLAS threads.
3. Forks the workers.
4. In each worker, caps BLAS again and restores that mask.

It never sets `KMP_AFFINITY` and never widens the mask to `os.cpu_count()`.
After starting a pool on a cluster node, call `worker_affinity_report(pool)` to
confirm that the workers are spread over CPUs.

## License

The code is released under the MIT License (see [LICENSE](LICENSE)). The
bundled data files in `src/qsokit/assets/` (filter response curves, the I Zw 1
and Tsuzuki et al. (2006) Fe II templates, and the unWISE atlas table) come
from their original public sources and keep the terms set by those sources.
