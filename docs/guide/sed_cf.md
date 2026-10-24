# SED 拟合与热尘覆盖因子

## 模型

以静止系波长 x（μm）为自变量，模型的 λL_λ 是：

```text
λL_λ(x) = [ 吸积盘幂律(disk_amp) + 黑体(dust_temp, dust_lbol) + cold_dust · CLUMPY_i(x) ] × exp(ec(x) · av_smc)
```

| 分量 | 参数 | 说明 |
|---|---|---|
| 吸积盘 | `disk_amp`（log） | 吸积盘模板乘以振幅 |
| 热尘 | `dust_temp`（K）、`dust_lbol`（log erg/s） | 单温黑体，温度限制在 500–2000 K |
| 冷尘 | `cold_dust`（log） | CLUMPY 环面模板，三个模板（`dust_model` = 0, 1, 2）各拟合一遍 |
| 消光 | `av_smc` | SMC 消光曲线的参数，上限 0.5 |

模型乘以各波段的滤光片响应，换算成观测 F_ν（用你传入的 `cosmo` 计算光度距离），再和测光比较。拟合用 `scipy.optimize.least_squares`：每个 CLUMPY 模板从两个初始温度（1000 K、1500 K）出发各拟合一次，共 6 次，取目标函数（高斯 χ² 加截断项）最小的一次。

## 导出量

| 列 | 定义 |
|---|---|
| `log_l5100` | 吸积盘分量在 5100 Å 处的 log λL_λ（erg/s），由 `disk_amp` 直接换算，不含消光 |
| `l_dust_1to3` | 模型热尘加冷尘分量在静止系 1–3 μm 上的积分光度 ∫L_λ dλ（erg/s，线性值） |
| `log_cf` | `log10(l_dust_1to3) − log_l5100`：热尘覆盖因子 |
| `av_physical` | 物理 A_V = −2.5·log10(e)·`av_smc` ≈ −1.086·`av_smc`。正值表示有红化；下限约 −0.54，负值表示比模板更蓝 |

`qsokit.constants.smc_av_to_physical` 把 `av_smc` 换成 `av_physical`。**做质量筛选时请用 `av_physical`，不要用 `av_smc`。**

## 误差和 χ²

- 默认 `include_cal=True`：高斯波段的误差取 √(σ_stat² + (cal_frac·|f|)²)，`chi2` 按这个误差计算。
- `chi2_stat` 是在同一组最优参数下、只用统计误差算的 χ²，仅供参考。
- 截断波段（`upper_limit`、`blend_upper`）不计入 `chi2`。它们的贡献记在 `cens_deviance`；`n_censored` 是截断波段数，`n_limit_exceeded` 是模型超过截断值的波段数。
- `ndof = nband − 5`。波段少时自由度很低，`chi2` 只能作参考。

## 状态码

| `status` | 含义 | 物理量 |
|---|---|---|
| `ok` | 至少一次尝试收敛，参数、预测和导出量都是有限值，且 L_dust > 0 | 有值 |
| `no_optical` | 没有任何光学波段（例如 LS DR9 没匹配上） | NaN |
| `no_ir` | 没有任何 WISE 波段 | NaN |
| `insufficient_bands` | 波段总数少于 5 | NaN |
| `optimizer_failed` | 6 次尝试都没有可接受的结果 | NaN |
| `worker_error` | 这个源的拟合函数自己抛了异常。这一块结果仍会写入 checkpoint，下次会复用 | NaN |

`success` 等于 `status == "ok"`。进程池本身坏了（例如 spawn 下脚本没有 `if __name__ == "__main__":`）**不是** `worker_error`：那种情况抛出 `WorkerPoolError`，并且不会把没写完的这一块记成 checkpoint。下面这些列只是诊断信息，**不是**质量门：
- `temp_at_lo_bound`、`temp_at_hi_bound`：温度是否落在 500 K 或 2000 K 的边界上；
- `jac_rank`、`jac_condition`：雅可比矩阵的秩和条件数，可以用来判断参数是否退化；
- `n_trial_accepted`、`n_trial_error`：6 次尝试中被接受和出错的次数。

结果表末尾还有几列运行信息（`worker_*`、`elapsed_s`、`affinity_*`），记录每个源由哪个进程拟合、耗时多少、CPU 绑定是否正常。

## 输出目录和续跑

```text
out_dir/
  model_contract.json   模型文件、模板、滤光片响应、宇宙学和截断设置的哈希
  chunks/               分块结果，中断后从断点继续
  results.parquet       合并后的结果
```

重跑时，模型、测光输入、宇宙学或截断阈值有任何变化，都会拒绝复用旧目录。错误里写出不一致的字段，例如 `cosmology` 或 `include_cal`。输入哈希不一致时，错误会说明测光或源表在这一块写完之后变了。换了设置就换一个新的 `out_dir`。

## CF 残差

CF 和 L5100、红移、黑洞质量都有关。`qsokit.cf.residual_cf_k` 对下式做线性回归，返回残差：

```text
log CF = k1·log L5100 + k2·log10(1+z) + k3·log M_BH + b
```

```python
from qsokit.cf import residual_cf_k

ok = result["success"].to_numpy()
resid, (k1, k2, k3, b) = residual_cf_k(
    result["log_cf"][ok], result["log_l5100"][ok], result["z"][ok], log_mbh[ok]
)
```

黑洞质量需要你自己提供，库不会替你估算。函数至少要 4 个有效的源，但 4 个源对 4 个系数恰好定解，残差全是 0；要得到有意义的残差，源数应远多于 4。`examples/04_cf_residual.py` 会处理按编号对齐和失败源的排除。回归得到的系数描述的是经验关系，不是因果改正。

## 库不替你做的选择

拟合核心（模型、模板、滤光片响应、优化流程）和原来生产时用的代码逐位相同。下面这些属于分析选择，没有写进本库，需要你自己决定：
- 宇宙学；
- 质量门（例如 `av_physical` 的上限）；
- W3、W4 用哪种测光、在几σ截断；
- 样本门限和分 bin 方式。
