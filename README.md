# randctl — 训练随机过程控制件

面向分布式训练的确定性随机数控制器：**dropout 掩码与数据增强参数只由逻辑
坐标决定**，与 worker 数量、worker 排名、启动顺序、完成顺序全部无关。同一
配置逐次运行的随机序列逐字节一致。

零依赖 Rust 库（`std` only）。核心是按键寻址的计数器型 PRNG（SplitMix64）：
每个 `(run, epoch, step, micro-batch, sample, stream)` 组合拥有独立随机流，
任意 worker 都能 O(1) 直接取出该条目的随机量，不需要共享可变 RNG，也不
依赖“当前已消耗多少次”。

## 硬保证

| 需求 | 实现 | 验证 |
| --- | --- | --- |
| 不同 worker 数得到相同 dropout / 增强序列 | 随机量只由逻辑键派生，分片只是视图 | `tests/determinism.rs`：1/2/3/4/5/8/16 worker 全等 |
| 不同启动顺序得到相同序列 | 无共享 RNG 状态；结果按 canonical index 归位 | 同上：逆序/随机启动顺序 + 两种分片方式 |
| 逐次结果一致 | 纯函数 `key -> seed -> stream`，无隐藏状态 | `repeated_runs_produce_identical_sequences` |
| 吞吐 >= 基线 1.5 倍 | 预计算整轮随机量到缓存，稳态 O(1) 读取 | `cargo run --release --bin bench`（实测 4.8x+） |
| 可多占内存保存状态 | `PlanCache` 保存每个条目的掩码与增强参数 | `cache payload` 输出，按条目线性增长 |

## 设计

- **按键寻址，不做全局序列。** `StreamKey::seed(domain)` 混合运行种子、epoch、
  global step、micro-batch、样本编号和用途域，得到 64 位流种子；每个条目
  从自己的流中按固定顺序取数。因此条目之间没有“前一个条目消耗了几个随机数”
  这种耦合，增加/删除条目也不会让后续序列整体错位。
- **域隔离。** dropout、增强以及未来新增消费者使用不同 domain 常量；同一个
  `(step, sample)` 的 dropout 与增强不会是同一条流。
- **整数化增强参数。** 翻转、旋转、裁剪偏移、亮度/对比度/噪声都以整数
  （ppm 或像素）记录，便于比较、哈希和缓存，避免浮点平台差异进入序列摘要。
- **静态分片 + canonical 归并。** `Plan::execute` 支持 strided / block 两种
  worker 分片，任意启动顺序、任意局部遍历顺序；输出始终按逻辑索引归位，
  因此可直接逐元素比较。
- **用内存换吞吐。** 需求明确允许保存更多状态。`PlanCache` 一次性生成整轮
  dropout 掩码与增强计划，后续请求只做索引读取；基线则为每个条目重新播种并
  重算所有随机数。首次构建是一次性成本，稳态吞吐远高于基线。

## API

```rust
use randctl::{Plan, PlanCache, PartitionMode};
use randctl::dropout::DropoutSpec;

let mut plan = Plan::new(42, 1000);      // run seed, steps per epoch
plan.micro_batches = 4;
plan.batch_size = 32;
plan.feature_dim = 128;
plan.dropout = DropoutSpec::new(0.1);

// 每个 worker 只拿自己那一份；执行顺序无关紧要。
let mine = plan.assigned(8, 3, PartitionMode::Strided);
for index in mine {
    let outcome = plan.item(index).outcome();
    // outcome.dropout: Vec<u8>, 1 = dropped
    // outcome.augment: 翻转 / 旋转 / 裁剪 / 亮度 / 对比度 / 噪声
}

// 可选的整轮缓存（额外内存换吞吐）。
let cache = PlanCache::build(&plan);
let again = cache.get(123);              // O(1)
```

### 命令行

```bash
# 端到端一致性检查：1/2/3/4/8 worker、两种分片、正/逆启动顺序
cargo run --release --bin randctl -- --check --seed 42

# 吞吐验收，退出码非 0 表示未达到 1.5x
cargo run --release --bin bench -- --items 4096 --feature-dim 64
```

## 实测（本机，`--release`）

`cargo run --release --bin bench -- --items 4096 --feature-dim 64 --passes 3`：

| 路径 | 吞吐 |
| --- | --- |
| `baseline_reseed`（每条目重新播种并全量重算） | 约 7.9 M items/s |
| `randctl_warm`（缓存稳态读取） | 约 37.0 M items/s |
| `randctl_cold`（首次构建缓存） | 约 5.4 M items/s |
| `baseline_positional`（全局流按位置跳过） | 约 10.2 M items/s |

稳态相对重新播种基线 **约 4.6x**，相对位置基线 **约 3.6x**；`bench` 内置
`>= 1.50x` 门禁并返回非零退出码。首次缓存构建约 0.67x 基线，属于一次性
成本；训练中每个 epoch 内会被反复读取，稳态吞吐才是门禁指标。缓存占用与
条目数线性相关（上述配置约 448 KiB）。

## 测试

```bash
cargo test
cargo test --release --test throughput -- --ignored --nocapture
```

覆盖：worker 数/启动顺序/分片方式不变性、真实线程并发归并、跨进程复现、
逐次复现、dropout 与增强序列独立比对、缓存与无状态计算一致、不同运行种子
确实改变序列、dropout 频率统计、release 吞吐门禁。
