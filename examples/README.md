# Fit your own sources / 拟合你自己的源

Install qsokit first (`uv venv .venv && uv pip install -e '.[dev]'`), then run
these scripts from the repository root. Coordinates are degrees, redshift is positive, and measurements
are linear Fν in Jy with statistical σ in Jy. Example scripts explicitly use
**Planck15** as an example choice; the library requires the caller's
`cosmo`. On macOS the SED pool uses spawn; scripts need the supplied
`if __name__ == '__main__':` guard. Other platforms retain fork. A custom
worker fit function must be a pickleable module-level callable, not a lambda.

先安装 qsokit，再在仓库根目录运行下面的脚本。
坐标单位是度，红移必须大于零，测光用 Jy 表示的线性 Fν 和统计误差 σ。
示例显式选择 Planck15 作为例子，库本身不默认选择宇宙学。
macOS 使用 spawn，因此调用代码要放在脚本已有的 main guard 内；其他平台
保留 fork。自定义 worker 拟合函数须可 pickle，不能是 lambda 或局部闭包。

## 01 — Coordinates → LS DR9 → SED/CF / 坐标直接到 CF

```bash
uv run --no-project --python .venv/bin/python python examples/01_sed_cf_from_coordinates.py \
  examples/data/sources.csv --out-dir /tmp/qsokit-coordinate-demo --n-workers 2
```

Input columns: `name, ra, dec, z`; an existing `source_id` may replace `name`.
Names become `ext:<name>`, preserving case. Names must match
`[A-Za-z0-9][A-Za-z0-9._+-]{0,63}`. The nearest `brick_primary=1` LS DR9 object
within 1 arcsec supplies grz and W1–W3. Unmatched sources are not dropped:
their result rows report status `no_optical`. Outputs include
`sources.csv`, `ls_dr9_matches.parquet`, `photometry_long.csv`, `cf.csv`, and
the native resumable `results.parquet`/chunks. Network: one small TAP CSV
(800 bytes in the supplied three-quasar smoke), no images. The local smoke
completed in seconds; service latency and source count determine larger runs.
Use `--radius-arcsec` or `--w3-censor-nsigma` only as explicit analysis choices.

输入源表有 `name, ra, dec, z`，也可用 `source_id` 代替名字。默认在 1 角秒内
取最近的 LS DR9 主源，按 release 选 DECam 或 BASS/MzLS 光学测光，再接 W1–W3。
没匹配上的源仍保留结果行（状态 `no_optical`），不会静默丢弃。仅下载一个小 CSV，不下载图像；
本地三源联网冒烟为秒级，实际耗时随服务延迟和源数变化。输出含匹配表、长表、
CF 表和可续跑的拟合分块。改变拟合模型/宇宙学/上限门限时请换输出目录，不要覆盖
旧结果的契约文件。

## 02 — Own photometry → SED/CF / 自带测光

```bash
uv run --no-project --python .venv/bin/python python examples/02_sed_cf_own_photometry.py \
  examples/data/sources.csv examples/data/photometry_long.csv \
  --out-dir /tmp/qsokit-own-demo --n-workers 2
```

No network or downloads. The supplied long table is **measured LS DR9
photometry**, recorded by the opt-in smoke on 2026-10-23 for the three SDSS
quasars named by plate-MJD-fiber in `sources.csv`; it is not simulated data.
Coordinates and redshifts are catalogue values for these quasars. The raw
TAP replay is `tests/data/ls_dr9_quasars.csv`. The sample demonstrates the
workflow, **not sample-quality acceptance**: the first object's fitted A_V is
above a typical A_V quality cut. Local three-source fitting is
seconds-scale. For a new sample, supply its own identities/redshifts and
measurements; source order is retained and photometry joins by identity.

完全离线，不下载数据。示例长表是本次联网冒烟记录的三个真实 SDSS 类星体的
LS DR9 测光，不是模拟通量；源名中的数字是 plate-MJD-fiber。它只展示流程，
不表示通过科学样本质量门（第一个源的拟合 A_V 已超过常用的 A_V 门限）。本地三源
拟合为秒级。自己的源须配自己的红移和测光；输入源顺序保持不变，长表按身份关联。

### Long-table exchange contract / 测光交换格式

One row per `(source_id, band)`; missing coverage means **no row**, not an
invented limit. `validate_photometry` returns a validated copy and preserves
extra metadata. Seven core columns are required; the four nullable fields
below may be omitted and are filled with nulls.

| Column | Meaning / 约定 |
| --- | --- |
| `source_id` | Canonical SDSS, DESI or external identity; must exist in source table / 必须属于源表 |
| `band` | One of `qsokit.sed.linear.ALLOWED_NONIR_BANDS`: SDSS ugriz, DECam grz, BASS g/r + MzLS z, WISE W1–W4; no JHK/Y |
| `fnu_jy` | Finite **signed** raw Fν in Jy / 保留带符号原始通量 |
| `sigma_stat_jy` | Finite positive statistical σ in Jy / 正的统计误差 |
| `kind` | `gaussian`, `upper_limit` or `blend_upper` |
| `cal_frac` | Nullable nonnegative fractional calibration uncertainty / 可空的相对定标误差 |
| `cal_version` | Nonempty calibration provenance string / 定标版本 |
| `source` | Nonempty measurement provenance string / 测量来源 |
| `limit_nsigma` | Positive finite threshold **only for upper_limit**; null for gaussian/blend_upper |
| `ph_qual` | Nullable native quality flag string / 可空 |
| `cc_flag` | Nullable native contamination flag string / 可空 |

`upper_limit` is the event `f < limit_nsigma * sigma_stat`, not a replacement
flux. Keep the raw signed value, including negatives. `blend_upper` uses a
nuisance-partner marginalization and is **not** an ordinary frequentist upper
limit: do not attach a detection threshold to it. Statistical and calibration
errors are separate. The existing likelihood handles these kinds explicitly.
SourceTable rejects duplicate identities; the long-table validator rejects
duplicate source/band measurements and unknown/no-NIR bands.

每个身份/波段只能一行；无覆盖就是没有该行，不能捏造上限。`upper_limit` 记录
统计截断事件，不能把原始负通量替换成门限值；只有这种 kind 需要正的
`limit_nsigma`。`blend_upper` 是对非负混合伴源的 nuisance 边际化，不是普通的
频率学上限，因此不能填 `limit_nsigma`。统计误差与定标误差分列保存。

## 03 — unWISE forced photometry / W3、W4 图像强制测光

[03_w34_forced_photometry.py](03_w34_forced_photometry.py) supplies the imaging
pathway. It produces the same long-table format: replace matching
`(source_id, band)` rows before passing it to example 02, rather than appending
duplicate bands. See [assets/w34/README.md](../src/qsokit/assets/w34/README.md)
for asset provenance and scientific acceptance.

The source file matches examples 01 and 02: a `name` column becomes
`ext:<name>`, or pass `source_id`. `--n-workers` sets the pool size
(`--workers` is the same flag).

Unlike example 01, this downloads unWISE image/ivar/coverage coadds (about
19 MB per tile per band; one tile is 1.56° on a side) and queries LS DR9
neighbours for each touched tile. The same source set, atlas, PSF, and core
reuse the cache in `--workdir`. A different set refuses that directory and
names the keys that differ (`sources`, `atlas_sha256`, `files`).
Measured on a laptop, one process: a tile with about 200 sources takes about
30 s in W4 and 13 s in W3. The fixed calibration is not universal:

- W4 uses a quasar-derived pooled PSF and transfer K = 0.9098448921610497,
  σ_K = 0.0029526838491061936.
- `scientific_acceptance: false`: held-out T1–T3 passed, frozen A2/A3 injection
  checks failed, so treat W4 fluxes as **provisional**.
- Fainter sources or very different fields may need independent calibration.
- No W3 image-photometry K is packaged (W3 image fluxes are unscaled);
  LS DR9 W3 with 3σ censoring is the alternative.
- LS W4 is excluded by default because it is about 40% higher than AllWISE.
  `include_ls_w4=True` / example 01's `--include-ls-w4` is deliberate opt-in,
  not a scientific recommendation.

示例 03 的源表和示例 01 一样，可以用 `name` 列（转成 `ext:<name>`），也可以直接给 `source_id`。`--n-workers` 和 `--workers` 是同一个参数。它下载 unWISE 瓦片的图像、逆方差图和覆盖图（每块瓦片每个波段约 19 MB），并为每块瓦片查询 LS DR9 邻居。源表、星图、PSF 和核都没变时，`--workdir` 里的缓存会复用；其中任何一项变了，就会拒绝这个目录，并在错误里写出变了的字段名。输出仍是同一长表，接入示例 02 前须按身份/波段替换旧行，不能重复追加。笔记本单进程实测：约 200 个源的一块瓦片，W4 约 30 秒，W3 约 13 秒。W4 核和 K 来自 SDSS/DESI 类星体样本，对更暗或不同天区不能假定适用。

## 05 — offline synthetic W4 tile / 不联网的合成瓦片

```bash
uv run --no-project --python .venv/bin/python python examples/05_w34_forced_synthetic.py \
  --workdir /tmp/qsokit-w34-synthetic
```

No network and no committed image. The script generates a 2048×2048 tile at
run time and injects `fetch(url, dest) -> bool` and `tap(query) -> DataFrame`,
then runs the same `run_w34_forced` path as example 03 for one source,
`ext:synthetic`. `--n-workers` defaults to 1. One tile is about half a minute
on a laptop. The image is zeros, so the measured flux is deterministic.

不联网，仓库里也不存大图像。脚本在运行时生成一块 2048×2048 的瓦片，注入
`fetch` 和 `tap`，再走和示例 03 相同的 `run_w34_forced`。只有一个源
`ext:synthetic`。笔记本上大约半分钟。图像是零，所以测出来的流量是确定的。
T1–T3 通过但冻结 A2/A3 注入未通过，scientific_acceptance 仍为 false，只能
provisional 使用。W3 图像测光没有随包的 K，需要 W3 时可用 LS DR9 W3（3σ 截断）。

## 04 — CF residuals / 控制协变量后的 CF 残差

```bash
uv run --no-project --python .venv/bin/python python examples/04_cf_residual.py \
  my-sed/cf.csv --sources my-sources-with-masses.csv --out-dir /tmp/qsokit-cf-residual
```

No network/downloads; a small regression is normally much shorter than SED
fitting. Input needs `source_id, log_cf, log_l5100, z, log_mbh`. If masses are
not in the results, `--sources` supplies measured `log_mbh` matched by ID (or
`name`). At least four finite, valid rows are needed; with exactly four the fit is
exactly determined and every residual is zero, so use many more. The bundled three-source
sample deliberately contains **no invented black-hole masses** and therefore
cannot by itself fit this four-coefficient regression. Output retains all
identities, excludes unsuccessful fits from the regression, and writes
`cf_residual.csv` plus `cf_k_coefficients.json`; coefficients multiply
`log_l5100, log10(1+z), log_mbh, 1` in that order. This is a fitted relation,
not a causal correction or a sample-selection substitute.

不联网。已有结果须提供 `log_cf, log_l5100, z, log_mbh`；若拟合表没有黑洞质量，
用 `--sources` 按身份补入实测 `log_mbh`。至少需要四个有限的有效源（恰好四个时残差全为零，实际应远多于四个）；随包三源示例
没有虚构黑洞质量，不能单独做这个四参数回归。输出保留全部身份，失败拟合不进入
回归，并保存残差表和系数 JSON。它是经验关系拟合，不是因果校正或样本选择的替代。

## Offline and opt-in tests / 测试

```bash
uv run --no-project --python .venv/bin/python python -m pytest -q tests/test_user_examples.py
QSOKIT_NETWORK_TESTS=1 uv run --no-project --python .venv/bin/python python -m pytest -q -s tests/test_network_smoke.py
```

The normal suite injects the recorded TAP CSV and never requests the network.
The opt-in test alone contacts Data Lab and runs the real three-source example
01. / 常规测试注入已记录 CSV、完全离线；只有显式 opt-in 的测试访问 Data Lab。

## Low-luminosity AGN W2 excess ratio / 低光度 AGN 的 W2 超额比

```bash
python examples/lowlum_desi/quickstart.py
```

Runs the `qsokit.lowlum` workflow offline on synthetic DESI-like tables:
optical host twins, noise kernels from your own controls, held-out null and
injection checks, population posteriors and stratified bins. See
[lowlum_desi/README.md](lowlum_desi/README.md) for building the two input
tables from DESI DR1 files and [the guide](../docs/guide/lowlum.md) for the
contract. The output ratio is a ranking proxy within the analysed sample.

用合成的类 DESI 表离线跑通 `qsokit.lowlum`：光学双胞胎扣宿主、用自己的对照池建误差核、
留出零检验与注入检验、群体后验和分层分档。输出量只用于样本内排序。
