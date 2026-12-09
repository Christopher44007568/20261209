# 可恢复训练组件（Resumable Training）

训练中断（进程崩溃、抢占、手动重启）后，可以从最近一次检查点**精确续跑**的
PyTorch 组件。检查点同时保存模型、优化器、采样器、数据增强以及全部随机数
生成器的状态，保证恢复后的随机序列与不中断的参考运行逐位一致。

## 需求与验收

| 需求 | 实现方式 | 验证 |
| --- | --- | --- |
| 同时保留模型、优化器、采样器、数据增强状态 | 四类组件统一实现 `state_dict/load_state_dict`，由 `CheckpointManager` 聚合保存 | `tests/test_checkpoint.py` |
| 恢复前后随机序列一致 | 保存 Python `random`、PyTorch 全局与 CUDA RNG，增强使用独立 `torch.Generator` 并保存其状态 | `tests/test_recovery_e2e.py` |
| 恢复时间低于 5 秒 | 原子写入 + 单次 `torch.load`；580 万参数 / 66MB 检查点实测约 50ms | `tests/test_recovery_scale.py` |
| 重放数据不超过一个 epoch 的 10% | 检查点节奏（cadence）按“优化器步数 / 每 epoch 步数”校验，超预算立即拒绝 | `ReplayBudgetExceeded` |

## 包结构

- `src/resumable_training/stateful.py` — `Stateful` 协议与全局 RNG 快照/恢复。
- `src/resumable_training/sampler.py` — `ResumableSampler`，记录 epoch 与已消费
  偏移量，恢复时跳过已消费前缀而不消耗新随机数；支持 shuffle、跨 epoch 与分布式分片。
- `src/resumable_training/augmentation.py` — `StatefulTransform`，增强只从私有
  `torch.Generator` 取随机数，生成器状态随检查点保存。
- `src/resumable_training/checkpoint.py` — `CheckpointManager`，原子写
  （临时文件 + `fsync` + `os.replace`）、恢复计时、回放预算校验。
- `src/resumable_training/trainer.py` — 参考训练循环，演示组件如何串联。
- `examples/demo_recovery.py` — 端到端演示并打印四项验收证据。

## 快速开始

```python
from resumable_training import (
    CheckpointManager, ResumableSampler, StatefulTransform,
)

manager = CheckpointManager(
    "ckpt_dir",
    model=model,
    optimizer=optimizer,
    sampler=ResumableSampler(dataset, seed=42),
    transform=StatefulTransform(seed=43),
    checkpoint_every_steps=1,   # 每 1 个优化器步保存一次
    batch_size=batch_size,      # 用于按步数计算回放比例
    max_replay_fraction=0.10,
)

# 训练循环中
manager.maybe_save(global_step)

# 进程重启后
if manager.exists():
    info = manager.load()       # 超过 10% 回放预算会抛 ReplayBudgetExceeded
    global_step = info["global_step"]
```

## 回放预算语义

崩溃只会丢失**最近一次检查点之后**的计算，因此最坏情况下需要重放的数据量等于
一个检查点间隔（cadence）。管理器在构造和每次保存时校验
`cadence / 每 epoch 步数 <= max_replay_fraction`，加载检查点时再次校验磁盘上
记录的 cadence，防止用更宽松的配置读取旧检查点。

## 运行测试与演示

```bash
python -m pytest
PYTHONPATH=src python examples/demo_recovery.py
```

环境依赖见 `pyproject.toml`（PyTorch，CPU 版即可）。
