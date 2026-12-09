# 梯度累积组件（gradient-accumulation）

零依赖、可独立运行的 CPU 训练组件：在**同一批数据、同一初始参数、同一
优化器配置**下，对照整批更新与多段累积更新，并分别验收参数偏差和吞吐。

## 需求映射

| 需求 | 实现 | 验收 |
| --- | --- | --- |
| 可独立运行 | `python3 -m gradient_accumulation`，无第三方依赖 | CLI 退出码即验收结果 |
| 同一批数据对照整批/多段 | `BenchmarkConfig` 固定数据种子、批次和参数种子 | `run_experiment()` |
| 参数最大偏差 <= `1e-5` | 各段返回**未归一化的损失和/梯度和**，只在更新前除以总样本数一次 | `max abs(Δparam) <= 1e-5` |
| 吞吐 >= 整批模式的 80% | 固定步数、交替顺序、预热后取中位数计时 | `accumulated / full >= 0.80` |
| 速度不能抵消参数漂移 | 正确性与吞吐为两个独立门，`passed = correctness_ok and throughput_ok` | 漂移时即使吞吐更高也判失败 |

默认实测（本机 CPU）：4 段更新的参数最大偏差约 `5.6e-17`，吞吐约为整批的
`100.7%`。数值来自双精度累加，未使用低精度或近似更新换取速度。
内存上只增加一个与参数同尺寸的梯度缓冲；没有为了省内存而使用会改变更新
结果的近似，也不允许用更高吞吐覆盖参数偏差失败。

## 为什么不会漂移

普通实现常见的错误是分别计算每段平均梯度，再对段平均值取平均。样本数不
整除时会引入偏置。本组件统一使用和式语义：

```text
loss_sum    = Σ segments Σ samples 0.5 * (pred - target)^2
grad_sum    = Σ segments Σ samples ∂loss_sample
final_grad  = grad_sum / total_samples
```

因此一次多段更新在数学上等价于一次整批更新，仅保留浮点加法顺序差异。
每次 `step()` 只执行一次 SGD 更新并清空已累积状态。

## API

```python
from gradient_accumulation import GradientAccumulator, MLP, SGD

model = MLP((16, 32, 4), seed=7)
optimizer = SGD(model.params, lr=0.01)
accumulator = GradientAccumulator(model, optimizer, num_segments=4)

# 将一批数据切成 4 段，累积后更新一次：
accumulator.accumulate_batch(inputs, targets)
loss = accumulator.step()

# 也可自行跨多个 micro-batch 累积：
accumulator.zero_grad()
for micro_inputs, micro_targets in loader:
    accumulator.accumulate(micro_inputs, micro_targets)
accumulator.step()
```

关键接口：

- `accumulate_batch(inputs, targets, num_segments=None)`：按样本数切分同一批数据。
- `accumulate(inputs, targets)`：累积一个独立 micro-batch。
- `normalized_grads()`：按当前累计样本数归一化，可用于检查。
- `step()`：归一化、执行一次优化器更新并重置累积状态。
- `pending_samples` / `pending_segments`：当前累积进度。

模型使用单隐层 `tanh` MLP 和 MSE 的显式和式梯度。组件适用于“各样本梯度
可加”的损失；若训练含 BatchNorm、dropout 等批次相关或随机算子，需要固定
相应状态或使用能按样本线性分解的替代实现，不能直接假设等价。

## 运行

```bash
python3 -m gradient_accumulation
python3 -m gradient_accumulation --json
python3 -m gradient_accumulation --batch-size 512 --segments 4 --steps 6
python3 -m unittest discover -s tests -v
```

CLI 参数包括 `--batch-size`、`--segments`、`--steps`、`--repetitions`、
`--warmup`、`--hidden-dim` 和 `--lr`。验收不通过时退出码为 `1`；`--json`
输出适合 CI 解析的完整结果。

## 目录

- `gradient_accumulation/model.py`：MLP、双精度显式和式损失/梯度、测试数据。
- `gradient_accumulation/optimizer.py`：单次 SGD 更新。
- `gradient_accumulation/accumulator.py`：不均匀分段、累计、归一化和单次更新。
- `gradient_accumulation/experiment.py`：同数据正确性对照与吞吐验收。
- `gradient_accumulation/__main__.py`：命令行入口。
- `tests/`：梯度有限差分、分段等价、独立验收门和边界值测试。
