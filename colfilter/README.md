# colfilter — Rust 列式过滤扫描器（Python 可调用）

面向分析型查询的单列过滤扫描器：Rust 实现核心，PyO3 暴露给 Python。
流式分块扫描，命中行精确，吞吐远超 1.2 GB/s，常驻内存有界。

## 布局

- `core/` — 纯 Rust 核心：列式文件格式（`format.rs`）+ 扫描内核（`scan.rs`）
- `py/` — PyO3 绑定，产出 `colfilter` Python 扩展模块
- `python/` — 测试与基准脚本

## 构建

```bash
cargo build --release
cp target/release/libcolfilter.so python/colfilter.so   # 即可 import
```

## Python API

```python
import colfilter

# 写列式文件：列为 (名字, 数组) 或 (名字, 数组, 有效性掩码)
# 数组支持 numpy / array.array（int64/int32/uint8/float64）或 Python 列表
colfilter.write_file("data.colf", [("v", np_array_int64),
                                   ("x", np_array_f64, np_bool_validity),
                                   ("empty", np.array([], np.int64))])

colfilter.info("data.colf")                      # {'rows': N, 'columns': [...]}
n = colfilter.scan_count("data.colf", "v", "<", 100)
raw = colfilter.scan_indices("data.colf", "v", "<", 100)   # u64 LE bytes
idx = np.frombuffer(raw, dtype=np.uint64)                  # 零拷贝视图

# 零拷贝收集到预分配缓冲（推荐高选择率场景）
out = np.empty(rows, dtype=np.uint64)
n = colfilter.scan_indices_into("data.colf", "v", "<", 100, out)
idx = out[:n]
```

操作符：`==` `!=` `<` `<=` `>` `>=`（或 `eq/ne/lt/le/gt/ge`）。

## 精确性语义

- Python `int` 阈值全程保持整数精确比较（不经过 f64），>2^53 的大整数、
  `i64::MAX/MIN`、超出 i64 范围的任意精度 int 均精确处理。
- 分数阈值（如 `3.5`）对整数列按数学语义精确换算（`v < 3.5` ⟺ `v <= 3`）。
- f64 列对整数阈值按精确整数语义比较（可区分 2^53 与 2^53+1）。
- NULL（有效性位图）与 NaN 永不命中（`!=` 除外，遵循 IEEE/SQL 语义）。
- 空列（0 行或零长度负载）合法存在，扫描结果恒为空。

## 性能与内存

- 扫描按 4 MiB 分块流式读取（`pread` 风格 seek+read），常驻内存与文件
  大小无关；`scan_count` 零分配。
- 命中行收集使用无分支写内核（branchless collect），GIL 在扫描期间释放。
- 实测（300M 行 i64，2.4 GB 文件，本机）：
  - count 扫描 5.6–6.2 GB/s（选择率 0%/50%/100%）
  - 零拷贝索引收集 4.2 GB/s（50% 选择率，1.5 亿命中）
  - 扫描全程峰值 RSS ≈ 30 MB（裸 Python 进程，< 64 MB 上限）

## 测试与基准

```bash
cargo test --release                          # Rust 精确性测试
python3 python/test_exactness.py              # Python 端到端精确性（对照 numpy）
python3 python/bench.py                       # 吞吐基准（自动生成 2.4 GB 文件）
python3 python/memcheck.py --assert           # 64 MB 内存上限校验
./target/release/colfilter_bench              # 原生基准（含峰值 RSS）
```

## 文件格式（小端）

```
Header  (40B): magic "CLFLT001" | version u32 | flags u32
               | num_rows u64 | num_cols u64 | data_start u64
记录    (96B/列): name_len u32 | dtype u8 | flags u8 | reserved u16
               | data_off u64 | data_len u64 | valid_off u64 | valid_len u64
               | name[56]
负载:  各列 validity 位图（可选，0=NULL）+ 定长元素数组
```
