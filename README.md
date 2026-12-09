# mergeable-bloom-summary

零第三方依赖的 Rust 可合并集合成员摘要。核心是缓存行对齐的分块 Bloom 过滤器：
每个键通过确定性 SplitMix 哈希选择一个 512-bit（64 字节）块，7 个探针全部落在
该块内，因此标量查询通常只访问一条缓存行；摘要合并就是等长位图的逐字 OR。

## 需求对应

| 要求 | 实现与验证 |
| --- | --- |
| 插入、查询 | `insert_u64`、`insert_bytes`、泛型 `insert<K: AsRef<[u8]>>` 与对应 `contains`；另提供固定窗口预取批量接口 |
| 摘要合并 | `merge` / `merge_many` 按 `u64` 字做 OR；OR 满足交换律、结合律和幂等性 |
| 重复插入不变 | 位集合操作天然幂等；测试覆盖重复插入、自合并和 16 个相同分片合并 |
| 合并顺序无关 | 前向、反向、随机顺序及 `merge_many` 的编码结果与单摘要直接插入逐字节相同 |
| 错误否定为零 | Bloom 只置位不清位；1000 万/1 亿插入键全部回查成功，验收矩阵检查 635,846 个合并后键 |
| 误报率 < 1% | 默认 7 探针、设计负载 48 键/块；1000 万 held-out 查询实测 0.3573%，1 亿/2000 万完整档实测 0.8438% |
| 吞吐达到基线 3 倍 | 标准 1000 万档批量混合吞吐为教材式全局 Bloom 基线的 5.16x；完整 1 亿档为 5.04x |
| 内存上限固定 | 位图在构造时分配为 `Box<[CacheLineBlock]>`，之后插入/合并不再增长；提供 `with_memory_limit` 硬预算 |

## 本机验收结果

环境：Ubuntu 26.04、Rust 1.100.0 release、Intel Core Ultra 7 265K（20 核）、单线程基准。
性能数字会随 CPU 频率、共享负载和编译器变化；JSON 原始结果保存在 `artifacts/`。

默认标准档（`cargo run --release --bin acceptance -- --standard`，1000 万插入、
1000 万独立不存在查询，非 full 档运行 3 轮取最优）：

- 正确性检查：23,232 项，失败 0；合并矩阵回查键数：635,846。
- 已插入键漏报：`0`；实测误报率：`0.0035728`（35,728 / 10,000,000）。
- 摘要位图：`16,777,216` 字节（16 MiB）；进程峰值 RSS：19,632 KiB。
- 优化摘要批量混合吞吐：`106,575,792.5` ops/s。
- 教材式全局 Bloom 标量基线：`20,652,079.9` ops/s。
- 混合吞吐加速比：`5.1605x`（门禁 `>= 3.0`）；插入 `7.15x`，查询 `4.12x`。

完整档（`--full`，1 亿插入、2000 万不存在查询、128 MiB 位图）：

- 漏报 `0`；实测误报率：`0.008438`（168,760 / 20,000,000），仍低于 1%。
- 位图 `134,217,728` 字节；峰值 RSS `134,208` KiB。
- 批量优化摘要混合吞吐 `46,352,949.0` ops/s；基线 `9,197,913.9` ops/s。
- 混合加速比 `5.0395x`；插入 `6.72x`，查询 `4.06x`。

标准报告见 `artifacts/acceptance.json`，完整报告见 `artifacts/acceptance-full.json`。

## 快速使用

```rust
use mergeable_bloom::MergeableBloomSummary;

let mut summary = MergeableBloomSummary::with_capacity(10_000_000).unwrap();
summary.insert_u64(42);
summary.insert("user-session-abc");

assert!(summary.contains_u64(42));
assert!(summary.contains("user-session-abc"));
assert!(!summary.contains_u64(43));

let mut shard = MergeableBloomSummary::with_capacity(10_000_000).unwrap();
shard.insert_u64(43);
summary.merge(&shard).unwrap();
assert!(summary.contains_u64(43));

let encoded = summary.encode();
let restored = MergeableBloomSummary::decode(&encoded).unwrap();
assert_eq!(restored, summary);
```

分片场景中，所有分片必须使用相同的 `SummaryConfig`（相同块数、探针数和种子）。
推荐所有 worker 都按全局峰值键数调用 `with_capacity(global_expected_items)`，
然后各自插入本分区；reducer 用 `merge` 或 `merge_many` 合并。相同配置是直接 OR
合并且结果与插入顺序无关的前提；配置不一致时 `merge` 返回错误且不会修改目标摘要。

## 批量高性能接口

标量 API 每次查询访问一个缓存行；批量接口使用固定 64 槽软件流水线，提前发起
`_mm_prefetch`（x86_64，其他平台自动退化为普通迭代），队列大小不随输入长度增长：

```rust
use mergeable_bloom::MergeableBloomSummary;

let mut summary = MergeableBloomSummary::new(10_000);
let keys: Vec<u64> = (0..10_000).collect();

summary.insert_u64_batch_prefetched(&keys, 32);
let hits = summary.count_u64_batch_prefetched(&keys, 64);
assert_eq!(hits, keys.len() as u64);
```

`prefetch_distance` 会被限制在 `0..=64`；传 `0` 时使用标量循环。批量流水线的
判定和编码结果与标量路径完全一致，集成测试对 `0/1/2/7/31/32/64/128` 距离做了对照。

## 构造与内存预算

- `MergeableBloomSummary::new(expected_items)`：默认 7 探针、固定种子的便捷构造。
- `with_capacity(expected_items)`：按每块 48 个键的设计负载选择块数，并向上取到
  2 的幂以使用位掩码寻址；位图在生命周期内固定。
- `with_memory_limit(expected_items, memory_limit_bytes)`：当计算出的位图超过预算时
  返回 `SummaryError::MemoryLimitExceeded`。
- `SummaryConfig::fixed_memory(memory_bytes, probes, seed)`：显式指定固定位图配置。
- `bitmap_bytes()` 返回精确位图字节数；`memory_usage_bytes()` 另加摘要结构体本身。

默认格式为 64 字节头部 + 定长位图，包含魔数、版本、块数、探针数、种子、期望容量和
FNV-1a 校验和。`decode` 会校验长度、元数据和校验和，损坏或不兼容编码返回错误。

## 运行验证

```bash
# 格式、11 个集成测试和文档示例
cargo fmt --check
cargo test --release

# Clippy 零警告门禁
cargo clippy --all-targets --release -- -D warnings

# 一键执行上述检查并生成标准验收报告
./scripts/verify.sh

# 单独运行验收矩阵和基准
cargo run --release --bin acceptance -- --standard
cargo run --release --bin acceptance -- --full
```

验收程序会输出 JSON 到 `artifacts/acceptance.json`，也可用 `--output` 指定路径。
`--quick` 使用 50 万规模；`--standard` 默认 1000 万规模并进行 3 轮基准取最优；
`--full` 使用 1 亿插入、2000 万查询和 128 MiB 位图。

## 设计与边界

- Bloom 过滤器保证所有已插入键查询为真，因此错误否定为零；不存在键可能误报。
- 误报率取决于实际负载、探针数和哈希分布。不应持续插入超过构造时设计容量的键；
  对更严格的 SLA，应按峰值键数和可接受误报率选择更大的固定内存预算。
- 哈希为确定性 SplitMix/分块混合，便于跨进程、跨分片得到相同布局；它不是抗恶意
  构造的密码学哈希。
- 当前版本面向只插入、查询和合并；不支持删除或枚举原始键。需要删除语义时应在外部
  保留权威集合，或改用计数 Bloom/其他可删除结构。
- 合并要求配置完全一致；不同种子、探针数或块数的摘要不能直接 OR，因为探针位置不同。

## 目录

- `src/hash.rs`：确定性哈希、双哈希探针序列和 x86 缓存行布局常量。
- `src/bloom.rs`：`CacheLineBlock`、`SummaryConfig`、`MergeableBloomSummary`、
  编码解码、合并和批量预取。
- `src/baseline.rs`：验收用的教材式全局 Bloom 基线。
- `src/bin/acceptance.rs`：正确性矩阵、FPR/内存门禁和吞吐基准，输出 JSON。
- `tests/bloom_tests.rs`：11 个集成测试，覆盖漏报、FPR、合并顺序、序列化、
  内存固定、配置兼容和批量一致性。
- `scripts/verify.sh`：可复现的格式、测试和标准验收入口。
- `artifacts/acceptance.json`、`artifacts/acceptance-full.json`：本机验收证据。
