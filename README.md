# 量化点积：Python 调用 → Rust 批处理

把逐组在 Python 里做的 int8 量化点积，迁移到 Rust 共享库中批量执行。
Python 侧仅负责数据准备与 `ctypes` 调用，量化、整数点积、反量化全部在
Rust 内完成；零三方依赖（Rust 无外部 crate，Python 仅标准库）。

## 预算与实测

| 指标 | 预算 | 实测（1 万组，dim=256，4 线程） |
| --- | --- | --- |
| 相对 f64 高精度参考的最大相对误差 | ≤ 1% | 0.17% |
| 端到端批处理延迟（Python→Rust 单次调用） | ≤ 30 ms | ~2.8 ms |
| Rust 工作集（所有 worker 的 scratch 之和） | ≤ 64 MiB | 2.05 MiB |

其他维度同样达标（dim=1024 时约 13.5 ms / 8.05 MiB / 0.09%）。
相对旧的纯 Python 量化路径，500 组样本上约 84 倍加速，输出一致。

## 量化方案

- 每个向量独立做对称 int8 量化：`scale = max(|x|) / 127`，
  编码 `q = clamp(round(x / scale), -127, 127)`，零向量 scale 为 0。
- 点积在整数域计算后反量化：
  `dot(a, b) ≈ i8dot(qa, qb) * scale_a * scale_b`。
- 整数累加 widening 到 i64，任意维度都不会溢出。
- 内核按运行时特性分派：AVX-VNNI（`vpdpbusd`）→ AVX2 → 标量。
- 行按固定 chunk 分给多个 worker（`std::thread::scope`），每个 worker
  持有固定大小 scratch，工作集与总行数无关，只取决于 chunk/dim/worker 数。

## 目录结构

```
rust_qdot/          Rust crate（cdylib + rlib + staticlib，无外部依赖）
  src/quantize.rs   对称 int8 量化
  src/dot.rs        VNNI / AVX2 / 标量 i8 点积内核
  src/batch.rs      分块 + 多线程批处理、工作集核算
  src/lib.rs        C ABI 导出与单元测试
  src/bin/bench.rs  Rust 原生 benchmark
qdot/               Python 前端（ctypes，仅标准库）
  _native.py        动态库加载、符号绑定、自动 cargo build
  core.py           batch_dot / scratch_bytes 公共 API
  reference.py      f64 高精度参考、旧 Python 量化基线、确定性数据生成
bench/benchmark.py  端到端预算校验
tests/              unittest 正确性、边界、预算测试
scripts/build_rust.sh
```

## 构建

```bash
./scripts/build_rust.sh        # 等价于 cargo build --release -p rust_qdot
```

Python 端在首次导入时若找不到动态库，也会自动执行一次 `cargo build --release`。

## 测试与基准

```bash
cargo test --release --manifest-path rust_qdot/Cargo.toml   # Rust 单测
python3 -m unittest discover -s tests -v                     # Python 测试（含预算）
python3 bench/benchmark.py 10000 256 1024 4                  # N DIM CHUNK WORKERS
cargo run --release --manifest-path rust_qdot/Cargo.toml \
    --bin bench -- 10000 256 1024 4                          # 不依赖 Python
```

## Python API

```python
from qdot import batch_dot, scratch_bytes

out = batch_dot(a, b, n=10_000, dim=256, chunk=1024, workers=4)
# a / b: flat row-major float32 序列（array.array('f') 或普通数值序列）
# out:   array.array('f')，长度 n
scratch_bytes(workers=4, chunk=1024, dim=256)  # Rust 侧工作集字节数
```
