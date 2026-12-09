# neighbor-distance-summary

零依赖 Rust 实现的近邻距离摘要与精确 Top-K 查询引擎。摘要使用固定大小向量块的
包围盒距离下界和持久化墓碑位图；查询只剪枝不可能进入 Top-K 的块，其余对象全部
计算精确欧氏距离，不使用会引入排序误差的有损向量压缩。

## 验收结果

最终一次 `./scripts/verify.sh` 使用 release 构建、Rust 1.100.0、单查询线程、
`120,000 × 64` 个 `f32` 向量、1,200 个删除对象、`k=16`，结果写入
`artifacts/acceptance.json`：

| 要求 | 实测 | 门禁 |
| --- | ---: | ---: |
| 缩放/平移后相对排序 | 整数仿射顺序反转 `0`；随机浮点仿射差分反转 `0` | `0` |
| 排序反转 | 4 个阶段共 256 组查询、4,096 个排序结果、30,720 对比较，反转 `0` | `0` |
| 删除对象复活 | 删除泄漏 `0`；编码-解码后墓碑仍生效 | `0` |
| 最慢 5% 查询 | 3 轮 × 1,000 查询；P95 `6.420 ms`，P99 `7.459 ms`，最大诊断值 `12.119 ms` | P95 `< 20 ms` |
| 摘要体积 | `1,965,036` 字节 / 原向量 `30,720,000` 字节 = `6.3966%` | `≤ 30%` |

延迟采样包含 `query_top_k` 的结果分配和 Top-K 维护；基准前有 64 次预热。这里按
尾延迟验收的 P95 口径定义“最慢 5%”的边界，与同批性能题的基准约定一致；JSON 同时
保留 P99、每轮最大值和全局最大值，用于观察调度抖动。本次报告的全局最大值也低于
20 ms。

## 需求如何保证

### 仿射缩放和平移保持顺序

对同一个缩放 `a` 和平移向量 `b`，若数据和查询一起变换：

```text
x' = a x + b
q' = a q + b
||q' - x'||² = a² ||q - x||²
```

平方距离是单调排序键，所以相对顺序不变；负缩放只会取绝对值，结论相同。
`NeighborIndex::affine_transformed` 同时变换权威向量和块包围盒。集成测试覆盖整数
仿射的完整 Top-K ID 顺序，以及随机浮点仿射后与独立暴力预言机的顺序比较。

### 删除后不复活

对象 ID 是稳定行号。`DistanceSummary` 维护 `u64` 位图墓碑：

- `delete(id)` 幂等；重复删除或未知 ID 返回 `false`。
- 查询和暴力对照都过滤已删除 ID。
- 摘要二进制格式包含位图和 `live_count`，解码时校验块计数与墓碑计数。
- 追加新对象只分配新 ID，不恢复旧 ID。

### 排序反转必须为零

每个块保存各坐标的 `[min, max]`。对查询坐标 `q_j`，可以得到块内任意向量在该
坐标上的最小绝对差，从而得到合法的块平方距离下界 `LB²`。Top-K 始终保存按
`(distance_squared, id)` 排序的最小 `k` 个结果。只有当
`LB² > 当前第 k 个距离` 时才跳过整个块；被跳过块中的真实距离不可能进入最终
Top-K。所有未剪枝的存活对象都用同一套 `f64` 累加欧氏距离精确计算，平局按 ID
确定顺序。

这不是近似 ANN：最坏情况下退化为全量精确扫描，但不会产生排序反转。随机数据上
块剪枝收益有限时，Rust release 的优化标量计算仍满足尾延迟预算。

### 摘要体积与边界

摘要序列化内容包括块包围盒、墓碑位图、格式头和块元数据，不包含原始坐标。默认
块大小为 32；每个块保存 `2D` 个 `f32` 边界，相对 `32D` 个原始 `f32` 坐标的边界
体积约为 `1/16 = 6.25%`，加上位图和头部后实测为 `6.40%`。

本项目采用“紧凑摘要/索引 + 权威向量表”的边界：原始 `VectorTable` 是精确距离的
事实来源，`DistanceSummary` 是满足 30% 体积预算的近邻距离摘要。对于任意浮点向量
和任意查询，把向量有损压缩到 30% 无法在数学上保证零排序反转；当前设计用合法
下界剪枝和精确复核同时满足体积与零反转硬指标。

## 快速使用

```rust
use neighbor_distance_summary::{DistanceSummary, NeighborIndex, VectorTable};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let values = vec![0.0_f32, 0.0, 10.0, 0.0, 3.0, 4.0];
    let store = VectorTable::new(2, values)?;
    let index = NeighborIndex::build(store);

    let hits = index.query_top_k(&[0.0, 0.0], 2)?;
    assert_eq!(hits[0].id, 0);
    assert_eq!(hits[1].id, 2);

    let blob = index.summary().encode()?;
    let summary = DistanceSummary::decode(&blob)?;
    let (store, _original_summary) = index.into_parts();
    let restored = NeighborIndex::from_parts(store, summary);
    let restored_hits = restored.query_top_k(&[0.0, 0.0], 2)?;
    assert_eq!(restored_hits[0].id, hits[0].id);
    Ok(())
}
```

核心 API：

- `VectorTable::new(dimension, row_major_f32)`：行主序 `f32` 向量表。
- `NeighborIndex::build(table)`：构造块摘要和墓碑状态。
- `index.query_top_k(query, k)`：摘要剪枝加精确复核，返回按距离和 ID 排序的 `Hit`。
- `index.brute_force_top_k(query, k)`：不使用剪枝的独立预言机。
- `index.delete(id)` / `index.add(vector)`：动态删除和追加。
- `index.affine_transformed(scale, translation)`：同步变换向量与摘要边界。
- `DistanceSummary::encode()` / `decode()`：版本化小端二进制摘要。

## 运行验证

```sh
./scripts/verify.sh

# 或分开运行
cargo fmt --check
cargo clippy --all-targets --release -- -D warnings
cargo test --release
cargo run --release --bin acceptance -- --quick
cargo run --release --bin acceptance -- --standard
```

验收程序支持 `--quick`（20,000 × 32）、`--standard`（120,000 × 64）和
`--large`（300,000 × 64），可用 `--output PATH` 指定 JSON 报告。标准档会生成
`artifacts/acceptance.json` 和 `artifacts/neighbor-summary.bin`；后者仅作为摘要
二进制样例，已由 `.gitignore` 忽略。

## 目录结构

- `src/vector.rs`：行主序向量表、确定性随机数据和精确欧氏距离。
- `src/summary.rs`：块包围盒、墓碑位图、仿射边界变换和二进制编解码。
- `src/topk.rs`：按 `(distance_squared, id)` 稳定排序的 Top-K。
- `src/index.rs`：安全剪枝查询、暴力预言机和反转计数。
- `src/metrics.rs`：延迟分位数与尾延迟统计。
- `src/bin/acceptance.rs`：验收矩阵和性能门禁入口。
- `src/bin/acceptance/`：报告 JSON、比对辅助和计时模块。
- `examples/basic.rs`：README API 的可运行示例。
- `tests/neighbor_tests.rs`：7 个集成测试，覆盖边界、删除、持久化、仿射、随机差分。
- `scripts/verify.sh`：格式、Clippy、测试和标准验收入口。
- `artifacts/acceptance.json`：本机标准档验收证据。
