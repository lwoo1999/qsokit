# 测光

SED 拟合只接受一种测光格式：**长表**，每个“源 × 波段”一行。测光的来源可以有三种，最后都变成这张长表：

1. 按坐标从 LS DR9 取（`query_ls_dr9` + `ls_dr9_photometry`）；
2. W3/W4 强制测光（`run_w34_forced` + `forced_photometry_rows`，见 [w34_forced.md](w34_forced.md)）；
3. 你自己的测光，按下面的格式整理。

## 从 LS DR9 取测光

```python
from qsokit.catalogs.ls_dr9_tap import query_ls_dr9
from qsokit.sed.ls_photometry import ls_dr9_photometry

matches = query_ls_dr9(sources, radius_arcsec=1.0)
photometry = ls_dr9_photometry(matches, w3_censor_nsigma=3.0, include_ls_w4=False)
```

`query_ls_dr9` 的行为：
- 在 `radius_arcsec` 半径内，取最近的一个 `brick_primary=1` 的 LS DR9 tractor 源；
- 返回的表和输入源一一对应，没匹配上的源 `matched=False`；
- 返回列包括 `ls_id`、`release`、`ra`、`dec`（星表坐标）、`type`、`ebv`、`flux_g/r/z`、`flux_w1..w4` 及对应的 `flux_ivar_*`，另有 `separation_arcsec`。

`ls_dr9_photometry` 把匹配结果转成长表：
- **光学**：用 `release` 区分 DECam（`decam_g/r/z`）和北天的 BASS/MzLS（`bass_g`、`bass_r`、`mzls_z`），各自用对应的滤光片响应。银河消光用 `ebv` 改正。
- **W1/W2**：LS DR9 tractor 的 unWISE 强制测光，按 WISE flat-fν 的 Vega 零点换成 Jy（`qsokit.constants.WISE_FLAT_FNU_JY`），不是按 AB nanomaggy 直接换算；两者相差约 2.4%。自带 W1/W2 测光时请用同样的约定。
- **W3**：先按统计 SNR 截断，SNR < 3 的行改成 `upper_limit`，原始带符号流量保留。
- **W4**：默认不用。LS DR9 的 W4 比 AllWISE 系统偏高约 40%（在 200 个孤立类星体和 17 颗恒星定标源上核对过）。`include_ls_w4=True` 可以强行加入，但不建议。
- `ivar ≤ 0` 的波段直接不出现，不会编一个上限。

光学的 g/r/z 和 W1–W3 一共最多 6 个波段。拟合至少需要 5 个波段，且至少各有一个光学波段和一个 WISE 波段。

## 测光表格式

每个 `(source_id, band)` 一行。没有覆盖的波段就不写这一行，不要填 NaN，也不要编上限。

| 列 | 必填 | 含义 |
|---|---|---|
| `source_id` | 是 | 必须在源表里 |
| `band` | 是 | 见下面的波段名 |
| `fnu_jy` | 是 | 测得的 F_ν（Jy），**保留正负号**，负值也照写 |
| `sigma_stat_jy` | 是 | 统计误差（Jy），必须大于 0 |
| `kind` | 是 | `gaussian`、`upper_limit` 或 `blend_upper` |
| `cal_version` | 是 | 定标版本的说明字符串，自己起名即可 |
| `source` | 是 | 测量来源的说明字符串 |
| `cal_frac` | 否 | 相对定标误差（例如 0.03 表示 3%），可以为空 |
| `limit_nsigma` | `upper_limit` 必填 | 截断阈值 k；其他 kind 必须为空 |
| `ph_qual`、`cc_flag` | 否 | 原星表的质量标记，只做记录 |

波段名（`qsokit.sed.linear.ALLOWED_NONIR_BANDS`）：

| 系统 | 波段名 |
|---|---|
| SDSS | `sdss_u`、`sdss_g`、`sdss_r`、`sdss_i`、`sdss_z` |
| DECam | `decam_g`、`decam_r`、`decam_z` |
| BASS / MzLS | `bass_g`、`bass_r`、`mzls_z` |
| WISE | `wise_w1`、`wise_w2`、`wise_w3`、`wise_w4` |

近红外（J/H/K/Y）目前不在 SED 模型的波段集里，会被拒绝。

检查格式：

```python
from qsokit.sed.photometry_table import validate_photometry

photometry = validate_photometry(my_table)   # 格式不对时抛出 ContractError，指出行号、源和问题
```

`fit_sources` 内部也会调用它。

## 三种 kind 的含义

| kind | 似然 | 什么时候用 |
|---|---|---|
| `gaussian` | 高斯：((f − m)/σ)² | 普通测量 |
| `upper_limit` | −2 ln Φ((kσ − m)/σ_eff) | 测量没过阈值 k：记录的是“f < kσ 这件事发生了” |
| `blend_upper` | −2 ln Φ((F − m)/σ_eff) | 目标和光学伙伴源在 WISE 里分不开，F 是混合总流量 |

- m 是模型流量。拟合默认把定标误差算进来：σ_eff = √(σ² + (cal_frac·m)²)。
- `upper_limit` 不会把流量换成阈值，原始流量照常保留，只是似然改用截断形式。
- `blend_upper` 是对未知伙伴流量（非负、平坦先验）做边际化，**不是**普通的上限，不能填 `limit_nsigma`。
- 截断波段不计入 `chi2`，它们的贡献另记在 `cens_deviance`。

## 自带测光的建议

- 流量统一换成线性 F_ν（Jy），不要用星等或 log。
- 统计误差和定标误差分开填：`sigma_stat_jy` 只放统计误差，定标误差放进 `cal_frac`。
- 混合来源时，同一个波段只能保留一个来源的那一行。
- 参考做法：`examples/02_sed_cf_own_photometry.py` 和 `examples/data/photometry_long.csv`（3 个真实类星体的 LS DR9 测光）。
