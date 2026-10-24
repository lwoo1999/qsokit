# 快速开始：从源表到 CF

假设你有一张源表 `sources.csv`：

```text
name,ra,dec,z
SDSS-9345-57713-519,0.0053169715708918375,-2.0332732910015636,1.36
SDSS-1091-52902-108,0.057506,-0.913001,1.840606
SDSS-685-52203-198,0.061779,-1.1752,1.901439
```

坐标单位是度（J2000），红移必须大于 0。`name` 只能用字母、数字和 `. _ + -`，最长 64 个字符，见 [sources.md](sources.md)。

## 1. 只用 LS DR9 测光（最快）

```python
import pandas as pd
from astropy.cosmology import Planck15

from qsokit.ids import SourceId
from qsokit.catalogs.ls_dr9_tap import query_ls_dr9
from qsokit.sed.ls_photometry import ls_dr9_photometry
from qsokit.sed.fit import fit_sources

if __name__ == "__main__":  # macOS 上多进程需要这一行
    sources = pd.read_csv("sources.csv", dtype={"name": str})
    sources["source_id"] = [str(SourceId.ext(n)) for n in sources["name"]]

    matches = query_ls_dr9(sources)              # 1″ 内最近的 LS DR9 主源
    photometry = ls_dr9_photometry(matches)      # grz + W1–W3，W3 在 3σ 截断
    result = fit_sources(
        sources, photometry,
        cosmo=Planck15,                          # 必填，没有默认值；这里只是示例
        out_dir="my-sed",                        # 中间结果，可续跑
    )
    result.to_csv("my-sed/cf.csv", index=False)
```

`result` 每个源一行，按输入顺序排列。最常用的几列：

| 列 | 含义 |
|---|---|
| `status`、`success` | `ok`/`True` 表示拟合收敛；其他状态见 [sed_cf.md](sed_cf.md#状态码) |
| `log_l5100` | 吸积盘分量在 5100 Å 处的 log λL_λ（erg/s） |
| `l_dust_1to3` | 静止系 1–3 μm 的热尘加冷尘光度（erg/s，线性值） |
| `log_cf` | `log10(l_dust_1to3) − log_l5100`，即热尘覆盖因子 |
| `av_physical` | 物理 A_V（SMC 消光） |
| `chi2`、`nband` | 高斯波段的 χ² 和参与拟合的波段数 |

联网量很小：每 200 个源发一次 TAP 查询，只返回几 KB 的 CSV。拟合在笔记本上每个源不到 0.1 秒（单进程）。新建的环境第一次运行可能要多等一两分钟（加载和编译依赖），之后就快了。

**注意：** 没匹配上 LS DR9 的源不会被丢掉。它们没有任何测光，在结果里的状态是 `no_optical`，各物理量为 NaN。

## 2. 加上 W3/W4 强制测光

LS DR9 的 W4 默认不用（已知比 AllWISE 偏高约 40%）。想要 W4 约束，可以对 unWISE 图像做强制测光，再把 W4 行并进测光表。下面接在第 1 节的脚本里，放在 `if __name__ == "__main__":` 下面：

```python
from qsokit.wise.w34_pipeline import run_w34_forced, forced_photometry_rows

    # 接在上面的 photometry 之后
    measured = run_w34_forced(sources, "my-w34", bands=("w4",))
    forced = forced_photometry_rows(measured)     # W4 流量和误差乘以随包的 K
    photometry = pd.concat(
        [photometry, forced[forced["band"] == "wise_w4"]], ignore_index=True
    )
    result = fit_sources(sources, photometry, cosmo=Planck15, out_dir="my-sed-w4")
```

- 同一个源的同一个波段只能有一行。LS 的表里默认没有 W4，所以可以直接拼接；如果你打开了 `include_ls_w4=True`，就要先删掉 LS 的 W4 行再拼接。
- 强制测光要下载 unWISE 图像：每块瓦片每个波段约 19 MB，一块瓦片约 1.56°×1.56°。在笔记本上测一块有约 200 个源的瓦片，W4 约 30 秒，W3 约 13 秒（单进程）。下载和邻居查询会缓存在 `my-w34/` 里，重跑时不再重复。
- **W4 定标是 provisional 的，** 用前请读 [w34_forced.md](w34_forced.md#定标状态)。
- 改了测光、宇宙学或截断阈值之后，要换一个新的 `out_dir`。旧目录会拒绝复用，错误里写出不一致的字段（例如 `cosmology`、`include_cal`），以免把不同设置的结果混在一起。
- W3/W4 的源表、星图、PSF 或核和上次不同时，`run_w34_forced` 会拒绝这个工作目录，并在错误里写出不一致的字段名。换一份输入就换一个新目录。
- 强制测光一个源都没留下行时，长表仍然带有列。`forced[forced["band"] == "wise_w4"]` 得到的是空表。

## 3. 下一步

- 已有自己的测光：跳过第 1 步，按 [photometry.md](photometry.md#测光表格式) 的格式准备长表，直接交给 `fit_sources`。
- 想控制 L5100、红移、黑洞质量后看 CF 的残差：见 `examples/04_cf_residual.py` 和 [sed_cf.md](sed_cf.md#cf-残差)。
- 命令行版本：`examples/01`–`04`，说明见 [examples/README.md](../../examples/README.md)。
