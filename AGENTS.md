# AGENTS.md

`qsokit`：多个类星体巡天分析项目共用的基础设施和科学方法。代码来自已经在服务器上跑过生产的分析流程。

## 什么能进来

原则：**方法进 qsokit，项目的选择留在项目仓库，以参数形式传进来。**

- **能进**：
  - 基础设施：天体身份（`SourceId`）、源表和拟合表、等数分 bin、星表读取与匹配、sha256、BLAS 绑核与进程池、原子写、run 目录、项目路径解析；
  - 单位、文献定标、仪器零点（`qsokit.constants`）；
  - 科学方法：SED 模型与拟合、读谱、Fe II、谱线、MBB、FIR/WISE 叠加、WISE 测光、CF；
  - 方法自带的小模板（尘埃模型、Fe II、波段响应），随包放在 `qsokit/assets/`。
  - 通用驱动：下载、TAP 查询、分瓦片测量这类可续跑的流程。工作目录由调用方传入；新代码的网络请求只经过 `qsokit.catalogs.datalab` 和 `qsokit.wise.w34_fetch`，并且可以注入假实现；
  - 给外部用户的入口和 `examples/` 示例。每个示例都要有离线测试。
- **不能进**：
  - 项目的选择：宇宙学、样本门限、红移范围、bin 数、bootstrap/MCMC 设置、样本计数。函数需要时改成必填关键字参数，不给默认值；
  - 数据路径（`/data3/...`、`/Users/...`）；大的外部数据由调用方显式传路径；
  - `fit_id` 名单；
  - jobs、图、审稿实验。

## 规范

- 用 uv 管理环境：`uv venv .venv && uv pip install -e ".[dev]"`；本地 Python 用 `./.venv/bin/python`。不用 conda，不用全局 pip。
- 服务器 Python 是 3.11（anaconda），所以 `requires-python >= 3.11`，不要用 3.12 以后才有的语法。
- 每个模块都要有测试，锁住它的不变量。`ruff check` 和 `ruff format --check` 必须干净。
- 从项目仓库移入代码时，**行为必须逐位相同**。等价性在项目仓库那边核对；qsokit 里只放冻结的期望输出（`tests/golden/`），测试不导入任何项目仓库。
- 公开名字一旦发布就不能改。新增可以，改名要走 deprecation。
- 天体身份只用 `SourceId` 或 `source_id` 列。跨函数不传整数下标。

## 保密

- 仓库里不出现未发表论文的标题、稿件号、期刊、项目代号或使用本库的项目仓库名。文档、docstring、注释、资产说明、测试、提交说明都一样。
- 说明来源时写方法本身（例如“在 SDSS/DESI 类星体样本上定标”），不写是哪篇论文用过。

## Git / 发布

- 本地：`/Users/wul/work/qsokit`，默认分支 `main`。
- 推送 GitHub 和打 tag 由 root（Claude）在用户确认后执行。其他 agent 不 push，也不运行 `gh`。

## 文档

- `docs/guide/`：给使用者的说明。新增或修改公开接口时，同一个提交里要更新对应页面，例子要能跑。
- `examples/`：每个示例都要有离线测试。

