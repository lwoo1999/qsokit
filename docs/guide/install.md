# 安装

需要 Python 3.11 或更新版本。推荐用 [uv](https://docs.astral.sh/uv/)。

## 作为依赖装进你的项目

仓库目前是私有的，需要先被邀请为协作者，并在 GitHub 账户里配置好 SSH key。

```bash
uv add "qsokit @ git+ssh://git@github.com/lwoo1999/qsokit@v0.4.0"
```

没有配 SSH key、用 HTTPS 登录 GitHub（例如 `gh auth login` 之后）的话，把地址换成 HTTPS：

```bash
uv add "qsokit @ git+https://github.com/lwoo1999/qsokit@v0.4.0"
```

固定到某个 tag，可以保证结果可复现。不用 uv 项目管理时，可以改用：

```bash
uv pip install "qsokit @ git+ssh://git@github.com/lwoo1999/qsokit@v0.4.0"
```

可选依赖：

| extra | 用途 |
|---|---|
| `mcmc` | `qsokit.spectra.lines` 里谱线的 MCMC 拟合（`emcee`） |
| `dev` | 运行测试和 ruff |

带 extra 安装：`uv add "qsokit[mcmc] @ git+ssh://git@github.com/lwoo1999/qsokit@v0.4.0"`。

## 从源码开发

```bash
git clone git@github.com:lwoo1999/qsokit.git
cd qsokit
uv venv .venv && uv pip install -e ".[dev]"
./.venv/bin/python -m pytest -q
```

测试默认完全离线。数值结果用 `tests/golden/` 里冻结的期望输出锁住；联网冒烟测试只在设置 `QSOKIT_NETWORK_TESTS=1` 时才运行。

## 网络访问

计算函数都不联网。会联网的只有下面这些下载和查询函数：

| 模块 | 访问 | 什么时候用到 | 可注入替代实现 |
|---|---|---|---|
| `qsokit.catalogs.datalab` | NOIRLab Astro Data Lab TAP（LS DR9） | `query_ls_dr9`、强制测光查邻居 | 是（`tap=`） |
| `qsokit.wise.w34_fetch` | NERSC unWISE 图像 | 强制测光下载瓦片 | 是（`fetch=`） |
| `qsokit.catalogs.ls_dr9` | Data Lab TAP | 按已知 `ls_id` 批量取 WISE 测光 | 否 |
| `qsokit.catalogs.allwise` | IRSA TAP | AllWISE 匹配 | 否 |
| `qsokit.wise.tiles` | NERSC unWISE 图像（curl） | 叠加用的瓦片下载 | 否 |
| `qsokit.wise.sdsswise` | NERSC unWISE 强制测光星表 | SDSS 先验的 unWISE 星表 | 否 |

前两项属于面向外部用户的流程，可以通过参数换成你自己的实现，便于离线测试或接入你自己的缓存。后四项是从原来的生产流程原样搬来的，保留了原来的下载方式，暂时不能替换。

## 并行

拟合和强制测光默认最多用 4 个进程（`n_workers=None`），可以显式指定 `n_workers`。

- Linux 上用 fork 启动进程，并保持父进程的 CPU 绑定掩码（在 MKL/libiomp 的机器上，这样可以避免所有进程挤到一个核上）。
- macOS 上 fork 不安全，所以用 spawn。这时脚本的调用代码必须放在 `if __name__ == "__main__":` 下面；如果自定义 worker 函数，它必须定义在模块顶层，不能是 lambda。进程池坏掉时会抛出 `qsokit.sed.parallel_fit.WorkerPoolError`，并且不会把没写完的那一块记成 checkpoint。

在集群上开大进程池之后，可以用 `qsokit.parallel.worker_affinity_report(pool)` 确认各进程确实分散在不同的 CPU 上。
