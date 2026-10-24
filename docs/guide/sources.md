# 源编号（SourceId）

qsokit 里每个天体只用一个字符串编号 `source_id` 来标识。函数之间传递的是这个编号，而不是表格的行号，所以表格怎么排序、怎么筛选，都不会把源对错。

## 三种编号

| 形式 | 构造 | 用途 |
|---|---|---|
| `sdss:<plate>-<mjd>-<fiber>` | `SourceId.sdss(plate, mjd, fiber)` | SDSS DR16Q 类星体，可以直接用库里的 DR16Q 读取器 |
| `desi:<targetid>` | `SourceId.desi(targetid)` | DESI 源，可以直接用库里的 DESI 读取器 |
| `ext:<name>` | `SourceId.ext(name)` | 你自己的源，名字由你决定 |

```python
from qsokit.ids import SourceId, as_source_id

str(SourceId.ext("J0001-0203"))      # 'ext:J0001-0203'
str(SourceId.sdss(9345, 57713, 519)) # 'sdss:9345-57713-519'
as_source_id("ext:J0001-0203")       # 解析并检查格式
```

`ext:` 的名字规则：第一个字符是字母或数字，后面可以有字母、数字和 `. _ + -`，总长 1–64 个字符，区分大小写。空格、`:`、`/` 都不允许。像 `SDSS J000001.27-020159.7` 这样的名字，可以写成 `SDSSJ000001.27-020159.7`。

## 哪些功能支持 `ext:`

| 功能 | `ext:` |
|---|---|
| LS DR9 按坐标取测光（`query_ls_dr9`） | 支持 |
| W3/W4 强制测光（`run_w34_forced`） | 支持 |
| 自带测光、SED 拟合（`validate_photometry`、`fit_sources`） | 支持 |
| CF 和 CF 残差（`qsokit.cf`） | 支持 |
| 按编号读 DR16Q / DESI 星表行、读 SDSS/DESI 处理好的光谱 | 不支持，会明确报错 |

最后一类功能是按 SDSS/DESI 编号去找文件的，`ext:` 的源没有对应的文件。遇到这种情况，库会抛出 `ContractError`，不会把 `ext:` 的源当成别的巡天去处理。

## 源表

接受源表的函数都要求有 `source_id` 列，其中不能有重复。用到坐标的地方需要 `ra`、`dec`（度），拟合需要 `z`（大于 0）。其他列不影响计算，但也不会带进结果表；需要时按 `source_id` 合并回去。
