# rollsum — Rust 批量滚动哈希

把原先逐次在 Python 中调用的滚动哈希迁移到 Rust 内核。Python 只负责准备
缓冲区、传入指针和收集结果；真正的逐字节扫描、状态推进和批量输出都在 Rust
中完成。Python 运行时不会逐字节回调。

## 契约

| 需求 | 实现与验证 |
| --- | --- |
| Python 调用转为 Rust 批处理 | `ctypes` 每次把整块数据或整组块交给 `cdylib`；核心循环在 Rust |
| 随机切块结果完全相同 | 状态跨 `update` 调用保留；任意空块/随机块切分与一次整块扫描逐值相同 |
| 重复调用结果完全相同 | 纯 `u64` 状态，无浮点、无随机状态；测试重复扫描与重复切块逐位比较 |
| 扫描速度 >= 1.5 GB/s | 当前机器 Python 端 3.2 GB/s，Rust 原生 3.0–3.2 GB/s；两处门禁低于 1.5 GB/s 均失败 |
| 哈希漂移不得计入吞吐 | 每轮扫描比较完整摘要；随机切块重复运行比较全部逐块摘要，任何变化立即非零退出 |

## 算法

使用 64 位 Gear rolling hash：

```text
hash = (hash << 1) + table[byte]    (mod 2^64)
```

- `table[256]` 由固定种子的 SplitMix64 混合生成；Python 参考实现与 Rust
  使用完全相同的表生成公式。
- 所有运算显式按 `u64` 环绕，Python 参考实现使用 `& (2^64 - 1)` 掩码；
  不存在有符号/无符号或浮点累加导致的数值漂移。
- 64 位状态等价于一个 64 字节滚动窗口，更早的贡献会被左移移出。该哈希用于
  快速批扫描，不是密码学哈希。
- 空输入摘要恒为 `0`；相同种子、相同字节流、相同切分状态永远得到相同值。

## Python API

```python
from rollsum import RollingHash, final_hash, hash_chunks, rolling_hash

values = rolling_hash(b"abcdef")          # array('Q')，每个输入字节一个值
digest = final_hash(data)                  # 最快路径，只返回最终 u64 摘要

# 增量状态：随机切块与整块扫描完全等价
h = RollingHash(seed=0x524F4C4C53554D31)
for chunk in randomly_sized_chunks:
    values = h.update(chunk)               # 每次调用返回该块内逐字节哈希
assert h.digest() == final_hash(entire_stream)

# 一次 Rust 调用处理整组块，并返回每块结束时的摘要
chunk_digests = hash_chunks(chunks)

with RollingHash() as hasher:
    hasher.update(data, emit=False)         # 不物化逐字节输出，返回摘要
```

`update_chunks()` 会把所有块指针和长度一次性传给 Rust，适合大量小块的批量
处理。输入支持 `bytes`、`bytearray` 及连续 `memoryview`；`bytes`/`bytearray`
路径不复制数据。

## 验证

```bash
./scripts/build_rust.sh
python3 -m unittest discover -s tests -v
cargo test --release --manifest-path rust_rollsum/Cargo.toml
python3 bench/benchmark.py
uv build --wheel          # 构建 wheel，并自动编译/打包平台动态库
./scripts/check.sh
```

Python 测试覆盖：独立 Python 参考逐位对照、随机输入、空输入、不同种子、
随机切块与整块扫描一致、空块、重复随机切块、逐块批量摘要、关闭/重置、
非法输入。Rust 测试覆盖：固定跨语言向量、任意切块逐值一致、批量摘要、
重复扫描无漂移。

性能门禁：

```bash
python3 bench/benchmark.py --bytes 134217728 --passes 5
cargo run --release --manifest-path rust_rollsum/Cargo.toml \
    --bin rollsum-bench -- --bytes 134217728 --passes 5
```

本机实测：

```text
scan: 128.0 MiB x 5 passes, best 3.631 GB/s, slowest 3.068 GB/s, digest=0x36746a514d4b7f6e
chunks: 35 pieces, final digest=0xfd3b76906d83e9a3, 4 repeated runs identical
stateful scan: 2.992 GB/s, digest=0x36746a514d4b7f6e
Rust native: 3.0-3.2 GB/s
```

吞吐只在一个完整扫描的摘要与首轮一致时被记录；任何哈希漂移都会使
`benchmark.py` 或 `rollsum-bench` 以非零状态退出。

## 目录

- `rust_rollsum/src/lib.rs`：Gear 内核、状态机、C ABI 和 Rust 单测。
- `rust_rollsum/src/bin/bench.rs`：无 Python 依赖的原生吞吐/漂移门禁。
- `rollsum/_native.py`：动态库定位、自动 release 构建和 `ctypes` 绑定。
- `rollsum/core.py`：`RollingHash`、逐字节、最终摘要和批量块 API。
- `rollsum/reference.py`：独立、逐位等价的纯 Python 参考实现。
- `tests/test_rollsum.py`：一致性与边界测试。
- `bench/benchmark.py`：端到端吞吐、切块和漂移门禁。
