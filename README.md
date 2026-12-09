# 20261209 — 可合并不同值计数摘要

基于 HyperLogLog 的不同值计数（distinct count）摘要，满足：

- **合并不变性**：合并为寄存器逐位 `max`，满足交换律/结合律/幂等，
  合并顺序与重复元素不改变估计结果。
- **误差 ≤ 5%**：8160 个寄存器（理论标准误差 ≈ 1.15%），
  任意分片组合下实测最大相对误差 ≈ 2.2%。
- **合并速度 ≥ 基线 2 倍**：快速格式使用 u8 寄存器 + AVX2
  `_mm256_max_epu8`（运行时检测，含标量回退），相对 6-bit 紧凑
  基线实测加速 20 倍以上。
- **摘要 ≤ 8 KB**：32 字节头部 + 8160 字节寄存器 = 8192 字节。

## 结构

- `src/sketch.rs` — `FastSketch`（u8 寄存器，8192 B 编码）与
  `PackedSketch`（6-bit 紧凑基线，6152 B 编码），两者寄存器语义一致。
- `src/hash.rs` — 64-bit 哈希（stafford13 混合；字符串走 FNV-1a + 混合）。
- `src/bin/evaluate.rs` — 验收 harness：不变性检查、误差矩阵、合并基准，
  结果写入 `artifacts/acceptance.json`。

## 使用

```sh
cargo test --release              # 单元测试
cargo run --release --bin evaluate  # 生成 artifacts/acceptance.json
```

```rust
use distinct_summary::FastSketch;

let mut a = FastSketch::new();
a.add_u64(42);
a.add_bytes(b"user-session-1");
let mut b = a.clone();
b.merge(&a);              // 幂等：估计不变
let n = b.estimate();
let bytes = b.encode();   // 8192 字节
let c = FastSketch::decode(&bytes).unwrap();
```
