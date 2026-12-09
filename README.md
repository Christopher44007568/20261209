# mini_shard_clr — 跨 shard 负样本整理与乱序 ID 对齐的微型 PyTorch 对比学习系统

从空白目录搭建的 CPU/CUDA 无关实现：多个 shard 的样本 ID、正样本、负样本可以任意乱序到达，
系统按 **ID 而非位置** 完成行对齐、跨 shard 去重、语义权重一致性校验，再用两条数学等价的
损失路径（逐行串行参考 vs 分块批处理）输出与单机参考一致的 loss/梯度，并在分块即时反传下
降低峰值增量张量内存、提升吞吐。

默认验收配置（`seed=23, rows=512, dim=96, negatives_per_row=16, shards=8,
duplicate_every=3, chunk_size=16, temperature=0.07, num_threads=4, float32/CPU`）
实测（本机 WSL2 / torch 2.15.0+cpu / 4 线程，结果随机器负载波动，权威数值见
`artifacts/benchmark-cpu.json`）：

| 指标 | 串行参考 | 分块优化 | 门槛 | 结果 |
| --- | ---: | ---: | --- | --- |
| 单轮耗时（5 次中位数） | 84.27 ms | 11.29 ms | — | 加速 **7.47x**（≥1.5x） |
| 吞吐 | 6,076 rows/s | 45,362 rows/s | ≥ 串行 1.5x | PASS |
| 模型化峰值增量字节 | 7,359,684 B | 536,960 B | 下降 ≥20% | 下降 **92.70%** |
| loss 相对误差 | — | `1.89e-07` | < 1e-5 | PASS |
| 梯度相对误差（Frobenius） | — | `1.01e-07` | < 1e-5 | PASS |

合并账目与任务契约完全对齐：`9387` 条记录 → `512` 行、`2048` 个唯一样本、
`7339` 次“样本 ID 重复出现”（同一负样本被多行/多 shard 共享）、
`171` 个被移除的行内重复负样本槽位、`1018` 个出现在 ≥2 个 shard 的样本。

## 需求与实现对应

| 要求 | 实现位置 | 自动验证 |
| --- | --- | --- |
| 乱序 ID 对齐，不串样本 | `src/mini_shard_clr/merge.py` 以 `row_id` 对齐行、以 `sample_id` 建全局规范表，输出按 ID 确定性排序 | `tests/test_merge.py::test_arrival_order_is_irrelevant`、`test_alignment_matches_ground_truth_by_id_not_position` |
| 不重复负样本 | 每行负样本按 `sample_id` 去重；跨 shard 副本只保留一个槽位 | `tests/test_merge.py::test_string_ids_and_explicit_features`、`tests/test_duplicates.py` |
| 同一负样本跨 shard 语义权重一致 | 规范表只存一个 `weight`/特征；重复到达时逐值校验，冲突即抛 `ConsistencyError` | `test_conflicting_weight_is_hard_failure`、`test_conflicting_feature_is_hard_failure`、`test_same_negative_from_three_shards_uses_one_weight` |
| 负样本泄漏直接失败 | 负样本等于本行 anchor/positive 时抛 `NegativeLeakError`；行内 anchor/positive 身份冲突抛 `AlignmentError` | `test_negative_leakage_raises`、`test_conflicting_anchor_identity_raises` |
| 批次扩大后 loss/梯度与单机参考一致 | `loss.serial_contrastive_loss`（逐行完整图）与 `loss.chunked_contrastive_loss`（分块向量化）共用同一公式；多种子/尺寸/dtype 参数化 | `tests/test_equivalence.py`（含 float64 近精确、2048 行手工压测） |
| 吞吐 ≥ 串行 1.5x | 16 行一块的批量 gather/归一化/点积/CE，`chunked_train_step` 分块反传、梯度累加 | `tests/test_benchmark.py::test_default_acceptance_config_meets_all_gates` |
| 峰值显存降低 ≥20% | `memory.model_peak_memory` 按调度生命周期记账：串行保留全 R 行图，分块仅保留一块 | `tests/test_benchmark.py`、`tests/test_duplicates.py` |
| 重复出现不改变梯度/显存曲线 | 重复副本在合并阶段被吸收为同一规范批次；倍乘 1/3/6 份副本后批次张量、loss、梯度、内存账本完全不变 | `tests/test_duplicates.py::test_duplicate_multiplicity_does_not_change_batch_or_gradients` |

## 数据流与算法

```text
Shard(records=[ShardRecord(row_id, sample_id, role, feature, weight, shard_id), ...])
        │  任意 shard 顺序、任意记录顺序
        ▼
merge_shards()
  ├─ 全局 sample 注册表：sample_id → 唯一 feature[D] + 唯一语义 weight + 出现过的 shard 集合
  │    重复样本一致性校验（特征 allclose/equal，权重 isclose；不一致直接失败）
  ├─ 行槽位：row_id → anchor(sample_id) / positive(sample_id) / {negative sample_id: 计数}
  │    每行负样本按 ID 去重；负样本不得等于 anchor/positive（泄漏守卫）
  └─ 规范排序（数值/字符串/字节/元组的确定序）→ MergedBatch
       anchor_idx[R] positive_idx[R] negative_idx[R,K] negative_mask[R,K]
       embeddings[U,D] weights[U] + MergeStats
        ▼
加权 InfoNCE：q=normalize(E[anchor])；候选=[positive, neg1..negK]，c=normalize(E[cand])
logits = (q·c)/temperature + log(weight[sample])；target=0（positive 槽）；loss=mean_r CE_r
        ▼
两条等价调度：
  serial_train_step  : 逐行构造、累加一个完整图，最后一次 backward（串行基线/参考）
  chunked_train_step : 每 C 行批量计算，chunk_loss=(ΣCE_chunk)/R 后立即 backward，
                       梯度累加进 E.grad（与全量 mean loss 的梯度相同，仅累加顺序不同）
```

数值误差来源仅为 fp32 归约顺序；默认配置实测 loss/梯度相对误差约 `1e-7`，远低于 `1e-5`。
float64 下两条路径梯度相对误差 `< 1e-9`。

## 目录

- `src/mini_shard_clr/types.py`：`Role`、`ShardRecord`、`Shard`、`MergedBatch`、`MergeStats` 与错误类型。
- `src/mini_shard_clr/merge.py`：跨 shard 合并、ID 对齐、去重、一致性/泄漏校验。
- `src/mini_shard_clr/synthetic.py`：可复现乱序跨 shard 数据生成器（默认配置精确复现契约账目）。
- `src/mini_shard_clr/loss.py`：串行参考、分块等价前向、分块即时反传训练步、误差度量。
- `src/mini_shard_clr/memory.py`：`modeled_incremental_tensor_bytes` 峰值账本。
- `src/mini_shard_clr/benchmark.py`：`BenchmarkConfig`、`run_benchmark()` 与 CLI。
- `src/mini_shard_clr/model.py`：可训练嵌入表 + 优化器步；`examples/train_toy.py` 端到端演示。
- `tests/`：30 个用例（合并/对齐/重复不变性/数值等价/基准门禁/训练闭环）。
- `artifacts/benchmark-cpu.json`：最新一次默认配置基准的完整报告。

## 安装与运行

工作区已自带 `.venv`（Python 3.12 + `torch 2.15.0+cpu` + `pytest 9.2.0`），可直接使用。
如需重建：

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python --index-url https://download.pytorch.org/whl/cpu torch
uv pip install --python .venv/bin/python pytest
# 或：.venv/bin/python -m pip install -r requirements-cpu.txt pytest
```

一键验收（测试 + 重新生成基准工件 + 门禁断言）：

```bash
./run_checks.sh
```

仅跑测试：

```bash
.venv/bin/python -m pytest
```

基准 CLI（`--json` 输出与 `artifacts/benchmark-cpu.json` 同 schema）：

```bash
.venv/bin/python -m mini_shard_clr --json
.venv/bin/python -m mini_shard_clr \
  --rows 256 --dim 64 --negatives-per-row 8 --shards 4 \
  --duplicate-every 3 --chunk-size 16 --repeats 5 --warmup 1 --seed 23
```

Python API：

```python
from mini_shard_clr import make_synthetic_shards, merge_shards
from mini_shard_clr.loss import chunked_contrastive_loss

data = make_synthetic_shards()          # 8 个 shard、记录全局乱序
batch = merge_shards(data.shards)       # 规范对齐批次（与到达顺序无关）
emb = batch.embeddings.clone().requires_grad_(True)
loss = chunked_contrastive_loss(batch, emb, temperature=0.07, chunk_size=16)
loss.backward()
```

自定义记录：构造 `Shard(shard_id=..., records=[ShardRecord(row_id=..., sample_id=...,
role=Role.NEGATIVE, feature=vector, weight=semantic_weight, shard_id=...)])` 后交给
`merge_shards`；`row_id`/`sample_id` 支持 int/str/float/bytes/tuple 等可哈希 ID。

## 指标口径

- 耗时：`warmup` 次预热后跑 `repeats` 次完整前向+反传，取中位数；串行与分块在同一进程、
  同一 `torch.set_num_threads(4)`、同一规范批次上对比。
- 正确性：两条路径使用相同初始嵌入，比较标量 loss 的相对误差与梯度向量的相对 Frobenius 误差
  `‖g_fast−g_ref‖₂ / ‖g_ref‖₂`。
- 内存：CPU 环境无法用 CUDA allocator 统计隔离的激活峰值，故采用确定性的
  `modeled_incremental_tensor_bytes` 账本（缓冲区清单与生命周期见 JSON 的
  `memory_breakdown`）；共享嵌入表及其梯度作为模型参数不计入增量。代码设备无关，
  在 CUDA 上可直接用 `torch.cuda.max_memory_allocated()` 复核真实显存峰值。
- 合并耗时单独报告（`merge.seconds`），不计入吞吐对比；跨 shard 对账的开销属于
  “为正确性增加的通信/计算”，按任务约定不用于抵消加速收益。

## 设计取舍

- **正确性优先于通信量**：合并阶段对每个重复样本做特征/权重一致性校验，冲突立即失败，
  而不是静默取某一副本；这保证“同一负样本语义权重一致”是可验证的不变量。
- **去重发生在 ID 层而非张量层**：因此同一负样本被多行共享时只建一个规范向量，
  各行动态 gather 同一行；重复副本既不会产生多个候选槽，也不会重复累加梯度或放大显存曲线。
- **分块不等于改数学**：分块路径只是把逐行小算子换成等价批量算子，并把 `(ΣCE_chunk)/R`
  分块反传累加；测试覆盖分块大小 1/4/7/8/16 与多种批次规模。
