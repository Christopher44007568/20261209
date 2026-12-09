# 蓄水池采样组件（Reservoir Sampling）

面向任意分块、固定种子可复现的蓄水池采样实现，纯 Python 标准库，无第三方依赖。

## 需求与验收

| 需求 | 实现方式 | 验证 |
| --- | --- | --- |
| 任意分块、固定种子产生可复现样本 | 随机流只由种子和已消费元素数驱动（`SplitMix64`），与分块方式无关 | `tests/test_correctness.py` 中 5 种分块形状产出逐元素相同的样本 |
| 重复重采样纳入频率偏差 ≤ 1% | Algorithm L 保持标准纳入概率 `k/n` | 30 万次重采样，每个元素相对偏差断言 `< 1%` |
| 吞吐 ≥ 基线 1.5 倍 | Algorithm L 批量跳过，仅在替换点取随机数；序列块走快速路径 | `benchmarks/bench.py` 实测约 15–22×（n=1e6, k=1e3） |
| 内存 ≤ 样本容量两倍 | 只保留一个长度 `k` 的蓄水池与 O(1) 状态，不复制输入块 | `tests/test_memory.py` 用弱引用断言存活元素 ≤ `2k`，稳态恰为 `k` |

## 目录结构

- `reservoir_sampling/prng.py`：确定性 `SplitMix64` PRNG（开区间 `(0,1)` 均匀浮点）。
- `reservoir_sampling/sampler.py`：`ReservoirSampler`，Algorithm L，支持序列快速路径与通用可迭代对象路径。
- `reservoir_sampling/baseline.py`：`BaselineReservoirSampler`，教科书 Algorithm R，作为吞吐基线。
- `tests/`：复现性、均匀性（1% 偏差）、边界条件与内存上限测试。
- `benchmarks/bench.py`：吞吐与内存基准，未达 1.5× 目标时以非零码退出。
- `examples/usage.py`：分块输入与整段输入结果一致的示例。

## 使用方式

```python
from reservoir_sampling import ReservoirSampler

sampler = ReservoirSampler(capacity=100, seed=20261209)
for chunk in stream_of_chunks:      # 任意块大小，可逐元素也可整批
    sampler.add_many(chunk)
sample = sampler.sample()           # 返回蓄水池副本
```

`add_many` 同时接受列表/元组等序列（走批量跳过快速路径）和生成器等通用可迭代对象；
两条路径在相同种子下产出完全一致的样本。

## 运行测试与基准

```bash
python3 -m unittest discover -s tests -v
python3 benchmarks/bench.py
python3 examples/usage.py
```

## 设计要点

- **分块无关的可复现性**：所有随机决策来自同一个 PRNG 实例，其状态推进只依赖处理过的元素总数；
  同一条逻辑流无论如何切分，随机数消耗序列完全相同，因此样本逐元素一致。
- **Algorithm L**：蓄水池填满后，按几何间隔直接跳到下一个替换位置，跳过的元素只计数、不取随机数，
  随机数消耗从 O(n) 降到 O(k·log(n/k))，同时保持与 Algorithm R 完全相同的均匀分布。
- **数值安全**：`next_unit()` 保证严格 `0 < u < 1`，`log`/`log1p` 不会遇到零值。
- **内存**：序列块按索引访问、绝不复制；采样器仅持有一个 `k` 长度列表和标量状态。
