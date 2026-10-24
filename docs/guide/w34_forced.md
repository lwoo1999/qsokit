# W3/W4 强制测光

这是对 unWISE 图像的 W3/W4 强制测光：在 unWISE 全深度图像上，固定源的位置，拟合目标的 PSF 流量。

## 用法

```python
from qsokit.wise.w34_pipeline import run_w34_forced, forced_photometry_rows

measured = run_w34_forced(sources, "my-w34", bands=("w4",), n_workers=None)
rows = forced_photometry_rows(measured)   # 转成测光长表，W4 乘以定标系数 K
```

`sources` 需要有 `source_id`、`ra`、`dec` 三列。`source_id` 必须已经是规范形式（`desi:<整数>`、`sdss:<plate>-<mjd>-<fiber>` 或 `ext:<名字>`）。赤经要落在 `[0, 360]`，赤纬要落在 `[-90, 90]`，并且都是有限值。重复的身份会被拒绝，错误里写出这些身份。命令行版本是 `examples/03_w34_forced_photometry.py`，源表可以是 CSV 或 parquet；CSV 也可以用和示例 01 一样的 `name` 列，会转成 `ext:<name>`。

## 流程

1. 给每个源找最近的 unWISE 瓦片（随包附带瓦片目录 `allsky-atlas.fits`）。
2. 从 NERSC 下载这些瓦片的图像、逆方差图和覆盖次数图。每块瓦片每个波段约 19 MB。
3. 重新分配瓦片：源落在瓦片边缘或无效像素上时，改到已下载的、能完整覆盖它的相邻瓦片。
4. 向 Data Lab 查询 LS DR9 邻居：
   - 瓦片范围内 W1 SNR ≥ 5 的源，作为远处邻居一起建模；
   - 每个目标 6″ 内的所有源，作为可能的混合伙伴。
5. 逐块瓦片测量：
   - 目标、0.5 FWHM 内的伙伴、0.5 FWHM 到 60″ 之间的邻居各用一个 PSF 分量，再加一个常数天空背景，一起做加权最小二乘；
   - 误差取边际误差，再用同一瓦片上 60 个空白天区位置的强制拟合进行校准（只放大，不缩小）。
6. 判定每个波段的状态。

## 工作目录

`run_w34_forced` 的工作目录结构如下，各步都可以续跑：

```text
my-w34/
  allsky-atlas.fits
  <tile>/unwise-<tile>-w4-{img-m.fits, invvar-m.fits.gz, n-m.fits.gz}, done_w4.json
  neighbours/<tile>.parquet, <tile>.done
  measurements/<tile>.w4.parquet, <tile>.w4.done
  w34_manifest.json
  w34_run.json
```

`w34_manifest.json` 在开始下载之前写入。它绑定源表（身份、赤经、赤纬，按 float64 的字节）、波段，以及这次真正读到的星图、PSF 和核文件的 sha256。同一份清单会复用下载、邻居表和测量。清单不一致时抛出 `ContractError`，错误里写出不一致的字段名（例如 `sources`、`atlas_sha256`、`files`），并要求换一个新的工作目录；旧清单不会被覆盖。`w34_run.json` 只是跑完后的摘要（波段、`scientific_acceptance`、行数、代码版本），里面没有 K。

测量 `.done` 里记着输入文件的 sha256。这些哈希和磁盘上的文件不一致时，`run_w34_forced` 按磁盘上的字节重测，并用原子写替换旧的 parquet 和 `.done`。测量中途失败时，旧文件保持原样。没有 `inputs` 记录的旧 `.done` 仍按缓存读取。下载回执 `done_<band>.json` 不会在重测时被改写。每个请求的源和波段都必须恰好有一行，否则拒绝这个工作目录。

耗时参考（笔记本单进程）：一块约 200 个源的瓦片，W4 约 30 秒，W3 约 13 秒。下载速度取决于你到 NERSC 的网络。

## 输出

每个“源 × 波段”一行。主要列如下：

| 列 | 含义 |
|---|---|
| `status` | `detection`、`upper_limit`、`blend_upper`、`no_coverage`、`invalid` |
| `flux_jy`、`sigma_jy` | 目标流量和校准后的误差（Jy，**未乘 K**） |
| `blend_flux_jy`、`blend_sigma_jy` | 目标加伙伴的混合流量（用于 `blend_upper`） |
| `n_partner_within_half_fwhm`、`min_partner_sep_arcsec`、`max_abs_rho` | 混合伙伴的个数、最近距离、目标与伙伴流量的最大相关系数 |
| `sigma_scale_tile` | 空白天区给出的误差放大因子 |
| `psf`、`tile`、`n_fit_pix` | 所用 PSF、瓦片、参与拟合的像素数 |

状态判定（k = 3）：
- **`detection`**：f/σ ≥ 3。
- **`upper_limit`**：f/σ < 3，包括负流量。
- **`blend_upper`**：目标和伙伴分不开，即相关系数 |ρ| > 0.9，或者拆分后的误差超过混合误差的 3 倍。
- **`no_coverage`**、**`invalid`**：没有有效像素，或测量结果不是有限值。这两种状态不会生成测光行，也不会被当作上限。

## 定标状态

**请在使用前读完这一节。**

W4 用的是一个合并的经验 PSF 核，以及一个整体流量系数 K_W4 = 0.9098（σ_K = 0.0030）。这个系数把我们的测量转到 AllWISE 的流量尺度上。两者都是在一个 SDSS/DESI 类星体样本上定出来的：

- **通过了：** 留出样本上的三项检验（T1–T3）；
- **没有通过：** 冻结的 A2/A3 注入检验。原因有两个：一是空白天区流量分布的尾部，二是亮伙伴源附近孔径测光与拟合测光之间的偏差；
- **因此：** 定标记录里写的是 `scientific_acceptance: false`，只能作为 provisional（临时）定标使用。

这意味着：
- 对亮度、天区和定标样本（SDSS/DESI 类星体）相近的源可以使用，但要在文中说明它是 provisional 定标；
- 对更暗的源，或者天区很不一样（比如黄道附近、覆盖次数很少）的源，这个核和 K 没有验证过，需要自己再做定标；
- W3 图像测光没有定标过的 K（默认 K = 1）。需要 W3 时，可以考虑用 LS DR9 的 W3（见 [photometry.md](photometry.md)）。

定标记录原文在 `src/qsokit/assets/w34/w4_transfer_k.json`，资产来源和 sha256 在 `src/qsokit/assets/w34/README.md`。要换成你自己的核：给 `run_w34_forced` 传 `core_dir=`。要换成你自己的 K：给 `forced_photometry_rows` 传 `k_w4=`（`run_w34_forced` 不接收 K，也不会把 K 写进工作目录）。K 和随包的值不完全相同时，长表的 `cal_version` 是 `unwise_allwise_forced_userK`，不再声称随包的 AllWISE 转移定标。省略 K，或者 K 正好等于随包的值时，`cal_version` 仍是 `unwise_allwise_forced_allwiseK_v2`。空的长表也保留这些列，按 `band` 筛选得到的是空表。
