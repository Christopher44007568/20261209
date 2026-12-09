# actrecompute

从零交付的激活重计算（activation recomputation / gradient checkpointing）组件，
覆盖**选择性保存、分段重算、精确损失/梯度、窗口变化计数、协作取消和检查点恢复**。

默认运行时只依赖 Python 标准库，可直接用系统 Python 3.10+ 运行；另附可选的
真实 PyTorch 适配层，使用 `torch.utils.checkpoint` 执行同一套分段计划。

## 验收对应

| 需求 | 实现与验证 |
| --- | --- |
| 开启重计算后损失、梯度与未重算一致 | 基线与重算复用同一套逐层算子、反向内核和累加顺序；单步损失/参数逐位相等，原始梯度逐位相等，并通过有限差分检查 |
| 中断恢复后参数轨迹不变 | 检查点原子写入 + SHA-256 校验，保存模型、Adam 状态、步数、配置、累计计数；示例中 8 步轨迹恢复后损失和参数最大差为 `0.0` |
| 峰值显存下降 30% | 内存账本统计固定模型/优化器状态与完整 forward、recompute、backward 动态峰值；默认 24 层模型实测总峰值下降 `42.8%`（选择性）/ `44.1%`（均匀窗口） |
| 训练时间 ≤ 原版 1.4 倍 | 交错配对基准：预热 2 步、计时 8 步 × 3 轮；选择性耗时比中位 `1.350`、最大 `1.372`；均匀窗口中位 `1.345`、最大 `1.355` |
| 允许换内存但不能用数值偏差抵消 | 基准门禁同时要求精确性、显存和时间；任一不满足 `bench.py --assert` 退出码为 1 |
| 窗口变化不能写错重算次数 | 每个 step 新建计数器；计划值与实际 `segment_started/completed`、`layer_replayed` 分离，窗口逐次变化后累计值只加实际执行 |
| 取消不能多算重计算 | 取消点位于段边界/层边界；取消后只统计已完成层和段，未启动段不计；测试覆盖一段后取消与立即取消 |
| 峰值按完整反向过程统计 | 账本 phase 包含 `forward`、`recompute_forward`、`backward`；PyTorch 适配层用 `saved_tensors_hooks` 包裹前向到反向结束 |
| 选择性保存与中间结果恢复 | `selective_plan` 按代价做 minimax 分区；边界激活可序列化为带校验的 intermediate bundle，检查点包含完整训练状态 |

实测产物：`artifacts/recompute-benchmark.json`（完整 JSON 报告）和
`artifacts/example-output.json`（端到端续跑/取消输出）。

## 快速开始

```bash
# 无需安装第三方依赖
python3 -m unittest discover -s tests

# 一键：编译 + 全部核心测试 + 端到端示例 + 严格性能门禁
./scripts/verify.sh

# 只运行基准并写入 JSON；失败时返回非零
python3 benchmarks/bench.py --repeats 3 --steps 8 --warmup 2 --assert

# 端到端演示：8 步参考轨迹、第 4 步检查点恢复、段中取消计数
python3 examples/train_resume.py
```

可选 PyTorch 适配层：

```bash
pip install -e ".[torch,test]"
python -m unittest tests.test_torch_backend -v
```

## 编程接口

```python
from actrecompute import (
    ModelConfig, TrainConfig, RecomputeTrainer,
    SELECTIVE, UNIFORM, SAVE_ALL,
    save_checkpoint, load_checkpoint,
)

model_config = ModelConfig(batch_size=128, width=32, layers=24, seed=7)
config = TrainConfig(
    model=model_config,
    mode=SELECTIVE,       # 或 UNIFORM / SAVE_ALL
    save_budget=4,        # 选择性保存的内部边界数量
    learning_rate=1e-3,
)
trainer = RecomputeTrainer(config)

for step in range(10):
    result = trainer.train_step()
    print(step, result.loss, result.memory["peak_total_bytes"],
          result.counters["layer_replays_completed"])

save_checkpoint(trainer, "checkpoint.json", extra={"epoch": 1})
restored = RecomputeTrainer(config)
restored, extra = load_checkpoint("checkpoint.json", restored)
restored.run(6)
```

运行中可请求协作取消：

```python
from actrecompute import CancellationToken

token = CancellationToken()
token.request()  # 可由信号处理、看门狗或测试钩子调用
try:
    trainer.train_step(cancel=token)
except CancellationRequested as exc:
    print(exc.counters.summary())  # 只包含实际完成的重放
```

动态改变重算窗口不需要重建 trainer：

```python
trainer.train_step(mode=UNIFORM, window=2)
trainer.train_step(mode=UNIFORM, window=4)
trainer.set_window(8)  # 之后默认使用新窗口
```

## 设计要点

- **同一条数值路径**：基线保存全部逐层缓存并执行一次反向；重算路径先跑前向并只
  保留计划边界，再按段逆序重放。段内调用的 `forward_layer` 与 `backward_caches`
  和基线完全相同，全局层反向顺序仍是 `L-1 ... 0`。
- **选择性计划**：`uniform_plan(L, window)` 等距保存边界；
  `selective_plan(L, save_budget, costs)` 用动态规划最小化最大段代价，
  可把昂贵层（激活字节或实测重放代价）分散到不同段。
- **诚实内存账本**：`MemoryLedger` 分开记录固定的参数/梯度/Adam 状态和动态
  激活/梯度工作集；每个动态分配都有匹配释放，成功步结束时动态存活必须为 0。
- **事务式步数**：优化器只在整步反向与计数完成后更新；取消发生在安全段边界时
  不会提交半个优化器步。检查点采用临时文件 + `os.replace` 和 SHA-256 校验。

## 项目结构

```text
actrecompute/
  config.py          # ModelConfig / TrainConfig 与校验
  tensorops.py       # 确定性矩阵、tanh、MSE、梯度与比较内核
  memory.py          # 逻辑显存/激活字节账本、phase 峰值与分配句柄
  planning.py        # save_all / uniform / selective 计划与 minimax DP
  counters.py        # CancellationToken 与实际重计算计数
  errors.py          # 取消、检查点完整性、配置错误
  model.py           # 纯 Python MLP、逐层前向和段反向
  optimizer.py       # 可序列化 Adam
  checkpoint.py      # 原子 JSON 检查点与中间 boundary bundle
  trainer.py         # RecomputeTrainer：基线/重算步骤、取消、轨迹
  benchmark.py       # 同种子对比、比率聚合和门禁判定
  torch_backend.py   # 可选 PyTorch + torch.utils.checkpoint 适配层
benchmarks/
  bench.py           # CLI 基准，输出 artifacts/recompute-benchmark.json
examples/
  train_resume.py    # 8 步轨迹、第 4 步恢复、取消计数演示
tests/
  test_planning_memory.py
  test_equivalence.py
  test_resume_cancel.py
  test_performance_contract.py
  test_torch_backend.py  # 无 torch 时自动 skip
scripts/
  verify.sh          # 编译、测试、示例、严格基准
```

## 测试与验证

系统 Python 3.14（无第三方包）执行：

```bash
python3 -m unittest discover -s tests
```

当前核心套件包含 20 个测试；加入可选 PyTorch 测试文件后，系统环境显示
`21 tests, 1 skipped`（跳过的是 Torch 后端）。在装有 PyTorch 2.15 CPU 的
Python 3.12 环境中运行完整发现得到 `23 tests OK`，其中 Torch 适配层 3 项：

- 基线与 `torch.utils.checkpoint` 路径损失逐位相等；
- 梯度最大绝对差为 `0.0`；
- saved-tensor 峰值计量下降至少 30%（小型测试配置实测远高于阈值）；
- `torch.save`/`torch.load` 恢复模型与 Adam 状态。

正确性测试覆盖：

- `window=1,2,3,4` 与 `save_budget=0,1,2,4` 的单步损失和参数；
- 原始梯度逐位相等，而不只是参数近似；
- 6 步优化后参数和 Adam 状态与未重算版本完全相同；
- 24 个小参数的中心有限差分梯度检查（容差 `2e-5`）；
- 第 3 步检查点恢复后再跑 3 步，损失序列和参数最大差均为 `0`；
- 检查点篡改触发 `CheckpointIntegrityError`；
- 一段后取消与立即取消的实际计数；
- 连续切换窗口 `2 → 3 → 4` 的每步和累计计数；
- intermediate boundary bundle 的往返与校验和。

## 性能口径

默认基准配置为 `batch_size=128, width=32, layers=24, dtype_bytes=4`，
使用确定性 `(seed, step)` 批次，因此基线和重算访问完全相同的数据序列。
每轮先预热 2 步，再计时 8 步；三种模式在同一轮内按步交错执行、轮换顺序，
并以每模式所有计时步之和计算总时间。`--repeats 3` 产生 3 个配对轮次，
报告聚合比率的中位数和最大值，降低共享机器调度漂移。

内存不是只看某一个张量：`MemoryLedger` 的总峰值为
`fixed_bytes + step_peak_dynamic_bytes`，其中固定部分包括模型参数、梯度和
Adam 的 `m/v`，动态部分包括所有层缓存、重算区间激活和反向梯度工作区。
`phase_peaks` 分别记录 forward、recompute forward、backward/optimizer 阶段，
确保峰值口径覆盖完整反向过程。

本仓库的默认运行时是教学/验收友好的确定性 Python 内核；在真实 CUDA +
PyTorch 环境中，`torch_backend.py` 可直接映射到生产式 checkpoint，并用
`torch.cuda.max_memory_allocated()` 或 `SavedTensorPeakMeter` 统计设备峰值。
CPU 共享机器上的墙钟会受其他进程和线程调度影响，因此 `bench.py` 保留多轮
中位数和最大值；本次交付环境的最终门禁结果见
`artifacts/recompute-benchmark.json`。

## 恢复语义

完成一个优化器步后，`save_checkpoint` 写入：

- 模型权重与偏置；
- Adam 步数、一阶/二阶矩和超参数；
- 已完成训练步数；
- 完整 `TrainConfig`（模型结构必须匹配；重算模式/窗口可在恢复后改变）；
- 累计重算/取消计数和最近历史；
- SHA-256 校验和。

如果在段边界收到取消，当前步骤不会调用优化器，因此不会产生“部分参数更新”。
选择性边界也可通过 `save_intermediate_bundle` / `load_intermediate_bundle`
单独持久化和校验，用于中间结果审计或自定义续跑编排。

## 依赖

- 核心：Python `>=3.10`，无第三方依赖。
- 可选 PyTorch 后端：`torch>=2.0`。
- 可选测试工具：`pytest>=8`；现有 `unittest` 测试不依赖 pytest。
