# qsokit 使用指南

qsokit 是类星体巡天分析的共用方法库，代码来自已经跑过生产的分析流程。用它可以从一张自己的源表出发，依次完成以下几步：

1. 按坐标从 LS DR9 取光学和 WISE 测光；
2. 可选：对 unWISE 图像做 W3/W4 强制测光；
3. 拟合“吸积盘 + 热尘 + 冷尘 + SMC 消光”的 SED，得到 L5100、1–3 μm 热尘光度和热尘覆盖因子 CF。

## 从哪里读起

| 想做的事 | 读这一页 |
|---|---|
| 安装 | [install.md](install.md) |
| 十分钟内从源表跑到 CF | [quickstart.md](quickstart.md) |
| 给自己的源编号 | [sources.md](sources.md) |
| 取测光、自带测光、测光表格式 | [photometry.md](photometry.md) |
| 做 W3/W4 强制测光 | [w34_forced.md](w34_forced.md) |
| 理解 SED 模型、输出列和状态码 | [sed_cf.md](sed_cf.md) |
| 低光度 AGN：扣宿主后的 W2 超额比（热尘 CF 的排序代理）、误差核、分档 | [lowlum.md](lowlum.md) |
| 其他模块（FIR 叠加、光谱、星表读取等） | [modules.md](modules.md) |

能直接运行的脚本在 [`examples/`](../../examples/README.md)。

## 三条原则

- **分析的选择由你来定。** 宇宙学、样本门限、红移范围这类选择，库里没有默认值，必须作为参数传进去。文档里的 `Planck15` 只是示例。
- **拟合成功不等于样本合格。** `status == "ok"` 只说明优化器收敛、结果是有限值，并不表示这个源通过了科学质量门。质量门（例如对 `av_physical` 设上限）由你自己决定和施加。
- **已知局限写在明处。** W4 强制测光的定标是 provisional 的（注入检验没有全部通过）；LS DR9 的 W4 已知比 AllWISE 偏高约 40%。详见 [w34_forced.md](w34_forced.md)。

## 引用

引用信息待补。W3/W4 的 PSF 模型来自 [legacysurvey/unwise_psf](https://github.com/legacysurvey/unwise_psf)（BSD 3-clause），LS DR9 测光请按 Legacy Surveys 的要求致谢。
