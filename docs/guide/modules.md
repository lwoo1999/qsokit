# 模块一览

每个模块开头的 docstring 写明了它的约定，函数的 docstring 写明了参数单位和边界情况。这一页只告诉你该去哪里找。

标 ★ 的是面向外部用户的入口，前几页已经讲过。其余模块大多是从原来的生产流程原样搬来的：它们和特定的数据产品（DR16Q、DESI、H-ATLAS、unWISE）绑得比较紧，用之前请先读 docstring。

## 身份和表

| 模块 | 内容 |
|---|---|
| `qsokit.ids` ★ | `SourceId`（`sdss:`、`desi:`、`ext:`），`as_source_id` |
| `qsokit.table` | `SourceTable`（按 `source_id` 的源表）、`FitTable`（主键 `(source_id, fit_id)`）、`assert_aligned`、`scatter_fit_columns` |
| `qsokit.binning` | `bin_equal_n(table, *, mask, key, n_bins)`：先用 mask 选样，再等数分 bin |
| `qsokit.errors` | `QsoKitError`、`ContractError`、`AlignmentError` |

## 测光和星表

| 模块 | 内容 |
|---|---|
| `qsokit.catalogs.ls_dr9_tap` ★ | `query_ls_dr9`：按坐标取最近的 LS DR9 主源 |
| `qsokit.catalogs.datalab` | Data Lab TAP 查询（`tap_csv`、`box_clause`） |
| `qsokit.catalogs.io`、`match` | 读 FITS 星表（列名不区分大小写）、按天球坐标匹配回源表 |
| `qsokit.catalogs.sdss`、`desi` | DR16Q（Lyke+20 和 WS22）、DESI 类星体表 → `SourceTable` |
| `qsokit.catalogs.photometry_rows`、`ls_dr9_w34`、`ls_dr9`、`allwise` | 按 `source_id` 读 SDSS/DESI/LS DR9/AllWISE 的测光行 |
| `qsokit.catalogs.radio` | FIRST（2″）、VLASS（3″，SNR ≥ 5）射电宁静筛选 |
| `qsokit.sed.ls_photometry` ★ | `ls_dr9_photometry`：LS DR9 匹配结果 → 测光长表 |
| `qsokit.sed.photometry_table` ★ | `validate_photometry`、`PHOTOMETRY_COLUMNS` |
| `qsokit.sed.linear` | 各巡天流量到 Jy 的换算，`BandMeasurement`、`SourcePhotometry` |
| `qsokit.sed.censoring` | 截断似然、`threshold_censor` |

## SED 和 CF

| 模块 | 内容 |
|---|---|
| `qsokit.sed.fit` ★ | `fit_sources`：测光长表 → 每源一行拟合结果 |
| `qsokit.sed.linear_fit` | 单源拟合 `fit_source`、`result_row`、状态码 |
| `qsokit.sed.models`、`hc` | 吸积盘、黑体、CLUMPY 模板、SMC 消光；模型 SED 和 1–3 μm 积分 |
| `qsokit.sed.photon`、`filters` | 滤光片响应和光子计数的波段积分 |
| `qsokit.sed.parallel_fit`、`resume_hash` | 多进程、可续跑的分块拟合，以及输入和模型的哈希 |
| `qsokit.sed.ukidss` | UKIDSS YJHK（诊断用途，不在默认波段集里） |
| `qsokit.cf` ★ | `log_cf`、`residual_cf_k`、`cf_k_coefficients`、`apply_cf_k` |

## WISE

| 模块 | 内容 |
|---|---|
| `qsokit.wise.w34_pipeline` ★ | `run_w34_forced`、`forced_photometry_rows` |
| `qsokit.wise.w34_forced`、`w34_measure`、`w34_assign`、`w34_assign_run`、`w34_fetch`、`w34_neighbours`、`w34_rows`、`w34_assets` | 强制测光的各个步骤和随包资产 |
| `qsokit.wise.stack`、`stack_cal`、`tiles`、`photometry` | unWISE 图像叠加（按 1/L_bol 加权）和孔径测光，以及 W4 叠加孔径的定标 |
| `qsokit.wise.sdsswise` | NERSC 上以 SDSS 为先验的 unWISE 强制测光星表 |

## 远红外

| 模块 | 内容 |
|---|---|
| `qsokit.fir.stacking` | H-ATLAS 图像切块、叠加、PACS/SPIRE 测光 |
| `qsokit.fir.estimators`、`injection`、`diagnostics` | 叠加估计量（中位数、按 L_bol 归一的中位数）、注入检验、居中和宽度检查 |
| `qsokit.fir.mbb` | 修正黑体加 AGN 尘埃模板的拟合（`curve_fit` 加 MC 扰动） |
| `qsokit.fir.footprint` | H-ATLAS 覆盖区 |

## 光谱

| 模块 | 内容 |
|---|---|
| `qsokit.spectra.build`、`specm` | 把处理好的 SDSS/DESI 光谱重采样成静止系光谱矩阵 |
| `qsokit.spectra.composite` | 平均和中位数合成谱 |
| `qsokit.spectra.continuum`、`fe2`、`gauss`、`lines` | 幂律加 Fe II 连续谱、[O II] 和 [Ne V] 谱线模型 |
| `qsokit.spectra.availability`、`coverage_audit` | 光谱覆盖检查 |

## 其他

| 模块 | 内容 |
|---|---|
| `qsokit.constants` | 单位、文献定标、仪器零点；`smc_av_to_physical`、`calzetti_k` |
| `qsokit.physics.extinction` | 由 FIR 与 [O II] 的 SFR 比值推有效 A_V |
| `qsokit.parallel` | CPU 绑定、BLAS 线程限制、进程池（`worker_pool`、`fork_pool`、`worker_affinity_report`） |
| `qsokit.io`、`hashing`、`rundir`、`paths` | 原子写文件、内容哈希、带版本的运行目录、项目路径 |
