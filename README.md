# 20261209

Repository initialized for 20261209.

## csvnum — C++ 批量 CSV 数值列转换

高性能 CSV 数值列批量转换工具。1 GiB 输入约 1–2 秒处理完成，峰值 RSS 约
65 MB（远低于 256 MB 限制），转换语义与 Python 参考实现
`reference/csvnum_ref.py` 逐值一致（bit 级相等）。

### 构建与测试

```sh
make            # 生成 ./csvnum
make test       # 边界 + 随机模糊一致性测试（对比 Python 参考）
make bench      # 1 GiB 基准：耗时与峰值 RSS
```

### 用法

```sh
./csvnum [options] <input.csv> <output.csv>   # '-' 表示 stdin/stdout
  -c COLS       只转换指定列（1 起始，如 -c 2,3,5；默认全部列）
  -d DELIM      字段分隔符（默认 ','）
  --header      首行表头原样透传
  --empty=nan   空字段输出 nan（默认保持为空）
  --invalid=nan 无法解析的字段输出 nan（默认原样透传）
  -j N          worker 线程数（默认自动，最多 8）
```

### 转换语义（与参考一致）

- 字段首尾 ASCII 空白忽略；空字段默认保持为空。
- `nan` / `inf` / `infinity`（任意大小写、可带符号）→ NaN / ±Inf。
- 极端指数：溢出（如 `1e400`）→ `inf`；下溢（如 `1e-400`）→ 带符号的 0；
  次正规数（如 `5e-324`）精确解析。
- 支持 Python 风格的数字下划线（如 `1_000`）。
- 无法解析的字段（`abc`、`1e`、`--1`、`nan(1)` 等）原样透传，
  带引号字段保留原引号，不破坏 CSV 结构。
- 数值输出为最短往返形式（`std::to_chars`）；`nan`/`inf`/`-inf`。
- 引号感知：支持 `"..."` 包围的字段（含 `""` 转义、内嵌分隔符与换行），
  CRLF 行尾原样保留。

### 性能设计

reader → worker 池 → writer 三级流水线；输入按 2 MiB 批次在完整行边界
切分，批次对象在有界队列中循环复用，在飞数据有界（约 12 批），因此峰值
RSS 与输入规模无关。标量解析热路径使用 `std::from_chars`（零分配），
仅下划线数字、前导 `.`、超范围指数等罕见形态走 strtod 慢路径。
