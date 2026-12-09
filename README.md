# Step Scheduler

零第三方依赖的训练步进调度组件，统一管理学习率、权重衰减和梯度累积边界，并把动态微批、多 worker 等价、检查点恢复与协作取消纳入同一套确定性状态机。

## 需求映射

| 要求 | 实现位置 | 验收方式 |
| --- | --- | --- |
| 统一管理 LR、权重衰减、累积边界 | `step_scheduler/schedule.py`、`step_scheduler/accumulation.py`、`step_scheduler/scheduler.py` | `tests/test_scheduler_core.py` |
| 2/4/8 worker 与单机参考一致 | `step_scheduler/distributed.py`、`step_scheduler/acceptance.py` | `tests/test_equivalence.py` |
| 更新次数、衰减触发点、最终参数一致 | 规范事件流 `ScheduleEvent` / `StepEvent`，按规范顺序比较 | `run_equivalence_case()` |
| 相对误差低于 `1e-6` | 规范顺序的和式梯度与双精度浮点参考；当前确定性 workload 为逐位一致 | 全套验收输出 `max_relative_error=0` |
| 重复恢复不多走一步 | 原子 JSON 检查点保存已完成步数、游标、待累积梯度和参数；恢复只装载状态 | `tests/test_recovery_cancel.py` |
| 动态微批与末尾不足累计 | 支持微批数或样本配额边界；`finish()` 强制刷新非空尾窗，绝不跳过 | `test_tail_window_is_flushed_instead_of_skipped` |
| 取消 | `CancellationToken` 在微批边界协作取消，检查点保留窗口内状态 | `test_cancellation_blocks_next_microbatch_without_extra_step` |
| 调度开销低于单步 5% | `performance_check()` 分别测量参数更新内核与调度记账 | 本机实测约 `0.24%` |
| 状态内存固定、恢复低于 500 ms | 状态只含参数尺寸向量和固定计数，不保存历史；原子写检查点 | `memory_check()`、`recovery_cancel_check()` |

## 运行

```bash
python3 -m unittest discover -s tests -v
python3 -m step_scheduler --quick
python3 -m step_scheduler --json
python3 examples/quickstart.py
```

`python3 -m step_scheduler` 的退出码为 `0` 表示全部契约门通过，否则为 `1`。`--json` 输出完整矩阵、恢复、内存和性能报告。

本机 Python 3.12 实测：14 个 `unittest` 全部通过；完整验收包含 10 组边界/日程组合，每组对比 `w1` 参考与 `w2/w4/w8`，最大相对误差为 `0.0`；65,537 维参数的更新内核中位数约 `2519 us`，调度记账约 `6.09 us/update`，占比约 `0.24%`；4,097 维检查点恢复最大耗时约 `0.07 ms`。这些数值来自普通 CPU 容器，性能门仍按代码中的阈值实时判定。

## 基本接口

```python
from step_scheduler import (
    AccumulationRule,
    MicroBatchResult,
    SGDWeightDecay,
    ScheduleConfig,
    StepScheduler,
)

config = ScheduleConfig(
    initial_lr=0.04,
    lr_milestones=(2, 5, 8),       # 1-based optimizer update numbers
    lr_decay_factor=0.1,
    initial_weight_decay=0.01,
    wd_milestones=(3, 7),          # 权重衰减也可以有独立触发点
    wd_decay_factor=0.5,
)
rule = AccumulationRule.microbatches(4)  # 或 AccumulationRule.samples(32)
optimizer = SGDWeightDecay([0.1, -0.2, 0.3])
scheduler = StepScheduler(config, rule, optimizer)

for sequence_id, microbatch in enumerate(microbatches):
    outcome = scheduler.record(
        MicroBatchResult(
            sequence_id=sequence_id,
            sample_count=len(microbatch.samples),
            gradient=microbatch.gradient_sum,  # sum of sample gradients
        )
    )

tail = scheduler.finish()  # 末尾不足一个边界时照常产生最后一次更新
```

梯度必须是微批内样本梯度的**和**。窗口结束时调度器只做一次 `gradient_sum / window_sample_count`，然后把当前 LR/WD 传给优化器。默认参考更新为耦合权重衰减 SGD：

```text
p_new = p - lr * (average_gradient + weight_decay * p)
```

## 多 Worker 等价

`run_windowed_training()` 先按同一规则规划规范窗口，再由 `InlineWorkerPool`、`ThreadWorkerPool(2/4/8)` 或 `ProcessWorkerPool(2/4/8)` 并行计算窗口内各动态微批的梯度。结果始终按 `sequence_id` 的规范顺序喂给同一个 `StepScheduler`，因此 worker 数量只改变计算执行方式，不改变边界、浮点累加顺序、触发点或参数。

```python
from step_scheduler import ThreadWorkerPool, run_windowed_training

with ThreadWorkerPool(8) as pool:
    result = run_windowed_training(
        specs, config, rule, initial_parameters, pool
    )

result.final_parameters       # 与 InlineWorkerPool(1) 参考比较
result.scheduler.completed_updates
```

测试还包含真实 `multiprocessing` 进程池场景；线程池用于常规并发拓扑，进程池用于验证跨进程序列化后仍逐位一致。

## 恢复与取消

检查点采用临时文件加 `os.replace` 原子替换，内容包括调度配置、边界规则、已完成更新数、已处理微批/样本数、LR/WD 游标和当前值、窗口内梯度和当前参数。事件历史不由调度状态保存，而由外部 `EventSink` 收集，因此状态体积是固定的参数尺寸级别。

```python
from step_scheduler import load_training_checkpoint, save_training_checkpoint

save_training_checkpoint("artifacts/current-checkpoint.json", scheduler)
_, restored = load_training_checkpoint("artifacts/current-checkpoint.json")

for spec in specs[restored.processed_microbatches:]:
    ...
restored.finish()
```

取消通过 `CancellationToken` 协作生效：已提交的当前微批调用保持原子，下一次 `record()` 抛出 `TrainingCancelled`；此时窗口内未完成累积仍在检查点中，恢复后从该状态继续，不重放已处理微批。重复加载同一检查点不会增加 `completed_updates`。

## 关键不变量

- 每个非空累积窗口只执行一次更新；末尾非空残窗由 `finish()` 刷新。
- 不会合并两个更新，不会跳过末尾不足累计，不会通过从头重放换取恢复速度。
- 衰减里程碑按更新序号触发；即使参数已经接近 `lr_min`，里程碑计数和事件仍单独核对。
- 跨 worker 比较同时检查更新次数、完整事件序列、衰减点和参数相对误差；参数正常但衰减次数错误时验收失败。
- 调度器不依赖 NumPy、PyTorch、pytest 或网络；标准库即可运行全部验收。

## 目录

```text
step_scheduler/
  schedule.py       # LR/WD milestone schedule and trigger events
  accumulation.py   # microbatch/sample boundary rules and window planning
  scheduler.py      # state machine, cancellation, checkpoint state
  optimizer.py      # deterministic SGD with coupled weight decay
  workload.py       # deterministic samples, dynamic batches and gradients
  distributed.py    # inline/thread/process worker pools and canonical runner
  checkpoint.py     # atomic JSON checkpoint load/save
  acceptance.py     # matrix, recovery, memory and performance gates
  __main__.py       # python -m step_scheduler
tests/              # unittest regression suite
examples/           # runnable 1/2/4/8-worker demo
```
