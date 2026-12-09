# snapmerge — 训练参数快照同步合并器

零依赖、可独立运行的 CPU 组件：训练作业在不同完成时刻留下多份参数快照，
本同步器在**空目录**中独立完成一次确定性合并，输出唯一的参数、动量与平滑
副本（EMA）状态。成员可离线、重连、重复提交，最终状态只取决于已接收的
快照集合，与到达顺序无关。

## 需求映射

| 需求 | 实现 | 验收 |
| --- | --- | --- |
| 空目录独立合并 | `recover()` 拒绝非空输出目录，只从磁盘重新发现并校验快照 | `tests/test_recovery.py` |
| 样本基数决定权重 | 按 `sample_count` 加权：`Σ wᵢ·xᵢ / Σ wᵢ`，全部 `float64` | `tests/test_merge_correctness.py` |
| 动量、平滑副本、参数一致处理 | `TensorRole` 三类张量走同一加权通路，逐张量对齐 | `test_momentum_and_ema_are_weighted_too` |
| 参数版本决定取舍 | 每成员仅保留最高版本；低版本后到判 `stale_version` | `test_reconnect_keeps_highest_version_only` |
| 同一版本只进入一次 | `(member_id, version)` 键控台账，重复判 `duplicate` | `test_duplicate_version_enters_once` |
| 占位空快照不混入 | 零张量快照在消费前判 `placeholder` 拒绝 | `test_placeholder_snapshot_rejected` |
| 旧版本不混入 | `min_version` 版本下限，低于下限判 `stale_version` | `test_stale_version_floor_rejected` |
| 误差小于千万分之一 | 实测最大绝对误差 `1.8e-15`，门限 `1e-7` | `artifacts/bench_recovery.json` |
| 恢复 10 秒内结束 | 16 成员 × 3 张量 × 50 万元素，中位 `1.51 s` | `within_deadline` |
| 资源峰值 ≤ 原状态 1.3 倍 | 两遍流式：峰值/单份状态 `0.18` | `within_memory_ratio` |
| 可等待迟到作业核验 | 新空目录再次 `recover` 即纳入迟到成员，结果可复现 | `test_late_job_can_join_before_recovery` |
| 损坏快照不污染结果 | 每张量 sha256，合并前流式复校，坏成员被隔离拒绝 | `test_tampered_tensor_is_rejected` |

## 合并语义

1. **只解析清单的第一遍**：ingest 读取各快照的小体量 `manifest.json`，
   建立 `(member_id, version)` 一次性台账，并为每个成员记录最高版本的
   胜出快照；此阶段不加载任何张量字节。
2. **流式复校与累加的第二遍**：merge 先对胜出版本逐文件做 sha256 复校
   （字节哈希后即丢弃），再按固定分块从磁盘读取张量，乘以样本权重后
   累加，并通过 `NpyChunkWriter` 直接追加写入输出文件。

因此任意时刻驻留内存的活动数据只有“一块累加器 + 每成员一个分块”，
规模与成员数、张量总长度解耦；成员按 id 字典序处理，保证浮点舍入顺序
确定，重复运行逐位一致。

## 磁盘布局

输入快照（成员产出）：

```
snapshot_dir/
  manifest.json        # format, member_id, version, sample_count, 张量索引与 sha256
  tensors/<name>.npy   # 每个张量一个扁平 float64 NPY 文件
```

恢复输出（独立空目录）：

```
output_dir/
  manifest.json        # 合并版本、总样本数、成员数、输出张量 sha256
  tensors/<name>.npy   # 流式写出的合并张量
  recovery.json        # 耗时、纳入/拒绝清单与原因
```

## 库用法

```python
from snapmerge import SnapshotSynchronizer, TensorSpec, TensorRole, recover

specs = [
    TensorSpec("w", TensorRole.PARAMETER),
    TensorSpec("momentum", TensorRole.MOMENTUM),
    TensorSpec("ema", TensorRole.EMA),
]

# 独立恢复：输出目录必须为空，输入为快照目录或其父目录
result, report = recover(
    "recovered",
    ["snapshots/"],
    specs=specs,
    min_version=1,          # 旧版本下限
    deadline_seconds=10.0,  # 恢复预算
)

# 也可逐步 ingest（同一 (member, version) 自动只入一次）
sync = SnapshotSynchronizer(specs, min_version=1)
for path in snapshot_paths:
    sync.ingest_directory(path)
result = sync.merge()
```

拒绝原因（`report.rejected[].reason`）：`placeholder`、`stale_version`、
`duplicate`、`unknown_member`、`tensor_mismatch`、`malformed`。被拒绝的
快照不贡献任何样本权重或状态，即使指标曲线正常也不会被静默接纳。

## 命令行

```bash
python3 -m snapmerge verify snapshots/
python3 -m snapmerge merge recovered snapshots/ --min-version 1 --deadline 10
```

## 基准与测试

```bash
python3 -m unittest discover -s tests -v
python3 examples/demo_recovery.py
python3 benchmarks/bench_recovery.py --members 16 --numel 500000 --runs 3
```

基准在独立子进程中测量恢复，避免构建快照的内存污染峰值；计时与内存
仪表分离（`tracemalloc` 会拖慢逐元素运算，故只在专门的内存探测轮启用）。
最近一次结果见 `artifacts/bench_recovery.json`，三项闸门
（时限、内存比、误差）全部通过。

仅依赖 Python 3.10+ 标准库（`array`、`hashlib`、`json`、`struct` 等），
无需 NumPy 或任何第三方运行时依赖。
