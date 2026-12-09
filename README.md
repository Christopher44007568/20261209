# deterministic-resampling

确定性自助重采样（bootstrap）组件，为零依赖 Python 工程提供可复现的评估指标置信区间。相同固定种子下，分块大小、并发调度顺序和恢复路径都不会改变区间端点或重采样编号。

## 快速使用

```python
from deterministic_resampling import bootstrap_ci, bootstrap_ci_batch

metrics = [0.81, 0.77, 0.92, 0.85, 0.89, 0.73]
result = bootstrap_ci(
    metrics,
    seed=20261209,
    resamples=2000,
    confidence=0.95,
    chunk_size=64,
    workers=4,
)

print(result.status)        # BootstrapStatus.OK
print(result.interval)      # (lower, upper)
print(tuple(result.resample_ids))  # 0 .. resamples-1
print(result.sample_indices(7))    # 第 7 个重采样的稳定索引计划
```

批量调用对每个样本独立使用同一固定种子，结果与逐个调用单样本接口逐位一致：

```python
batch = bootstrap_ci_batch(
    [accuracy_values, f1_values, empty_values, [0.9]],
    sample_ids=["accuracy", "f1", "empty", "single"],
    seed=20261209,
    resamples=2000,
    workers=4,
)

print(batch["accuracy"].interval)
print(batch["empty"].status)   # EMPTY_SAMPLE
print(batch["single"].status)  # SINGLE_SAMPLE
```

## 明确状态

| 状态 | 含义 | 端点 |
| --- | --- | --- |
| `ok` | 至少两个有限样本值 | 百分位 bootstrap 区间 |
| `empty_sample` | 空样本 | `None` |
| `single_sample` | 单样本 | `(x, x)`，且状态显式标出 |
| `empty_batch` | 空批量调用 | 无结果项 |

非有限值（`NaN`、`±Infinity`）会被拒绝，不会把不确定结果伪装成正常区间。

## 可恢复运行

设置 `checkpoint_dir` 和稳定的 `run_id` 后，每个完成的块都会原子写入不可变检查点。中断后使用不同分块、不同并发数重新调用相同配置即可补齐缺失的重采样编号：

```python
def pause_after_half(done, total):
    if done >= total // 2:
        raise RuntimeError("simulated interruption")

bootstrap_ci(
    metrics,
    seed=20261209,
    resamples=2000,
    checkpoint_dir=".resampling-checkpoints",
    run_id="eval-20261209-v1",
    progress_callback=pause_after_half,
)

# 修复外部问题后再次调用；已完成编号会被跳过，端点与未中断运行完全相同。
resumed = bootstrap_ci(
    metrics,
    seed=20261209,
    resamples=2000,
    chunk_size=31,
    workers=8,
    checkpoint_dir=".resampling-checkpoints",
    run_id="eval-20261209-v1",
)
```

检查点目录包含 `manifest.json` 与内容寻址的 `chunks/chunk-*.json`。清单绑定精确数据集指纹、算法配置、`run_id` 和 `sample_id`：

- 数据内容或顺序变化、种子/重采样数/置信度变化会抛出 `CheckpointMismatchError`，不会混入旧记录。
- 同一配置重复运行只读取已有文件，不追加重复状态，也不改写历史文件。
- 批量恢复按 `sample_id` 隔离，一个样本变更不会污染其他样本。
- 同一检查点上的并发恢复由进程内锁和文件锁串行化。

## 确定性约定

- 统计量固定为样本均值；置信度区间使用 percentile bootstrap 的 `linear-type7` 线性插值。
- 每个重采样编号 `r` 只由根种子和 `r` 派生独立 SplitMix64 随机流，因此任务如何切块、哪个工作线程先完成都不影响结果。
- 输出编号固定为 `0 .. resamples-1`；`sample_indices(r)` 可审计任意重采样的索引序列。
- 样本顺序属于数据指纹的一部分。整数与对应浮点值在输入快照中按 double 规范化。
- 原生 C 后端与纯 Python 回退使用同一随机流和相同求和顺序，测试要求端点逐位一致。

## 性能与内存

首次调用会尝试用系统 `cc`/`gcc`/`clang` 编译 `deterministic_resampling/resample.c`；没有编译器或设置 `DETERMINISTIC_RESAMPLING_NO_NATIVE=1` 时自动使用纯 Python 回退。原生调用通过 `ctypes` 释放 GIL，因而可由 `ThreadPoolExecutor` 并行分块。

运行基准：

```bash
python3 bench/benchmark.py
```

本机典型结果（`n=2048`、`resamples=1024`、4 workers）：

```text
baseline:                            4,991 resamples/s
component:                         510,561 resamples/s
throughput speedup:                   102.3x  (要求 >= 1.5x)
Python heap peak / sample memory:      0.815  (要求 <= 2.0x)
native working buffer / raw sample:    1.500  (要求 <= 2.0x)
```

常规内存路径只保留样本 double 快照 `8*n` 字节和重采样统计缓冲 `8*B` 字节；当 `B <= n` 时合计不超过原始 double 样本的 2 倍。`B > n` 时统计值自动落入临时 SQLite，检查点模式也使用磁盘索引，避免随重采样数增长占用内存。基准脚本对吞吐和两条内存约束均作硬性判定。

## 验证

```bash
./scripts/check.sh
# 等价于
python3 -m unittest discover -s tests -v
python3 bench/benchmark.py
```

测试覆盖：不同分块与并发顺序、原生/回退逐位一致、单次/批量一致、采样编号稳定、空/单样本状态、磁盘溢写、中断恢复、并发恢复、数据与配置指纹隔离、历史文件不可变，以及 Python 堆与原生工作缓冲内存上限。
