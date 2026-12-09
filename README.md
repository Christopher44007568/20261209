# online-cov

纯 Python（仅标准库）在线协方差统计库，面向流式数据与分布式合并场景。

## 特性

- **在线更新**：Welford 递推，单遍扫描即可得到均值、方差、协方差、相关系数，无需保留原始数据。
- **缺失项处理**：`None` 与 `NaN` 视为缺失。
  - `nan_policy="pairwise"`（默认）：每对变量使用两者同时非缺失的行，信息利用率最高。
  - `nan_policy="listwise"`：任一字段缺失则丢弃整行。
- **乱序合并**：任意合并树顺序（左折叠、右折叠、平衡树、乱序块）结果一致，实测最大偏差 `~2e-14`，远优于 `1e-8` 预算。
- **超大偏移稳定**：每个变量维护可重定基的 origin（默认取首个观测值，也可显式传入 `offsets`），配合 Kahan 补偿求和；`1e15` 偏移、单位尺度下方差相对误差约 `3e-6`（接近双精度极限）。
- **低延迟合并**：合并只操作每变量 / 每变量对的常数大小摘要，与历史行数无关。

## 快速开始

```python
from online_cov import CovarianceAccumulator, merge

acc = CovarianceAccumulator(k=2, nan_policy="pairwise")
acc.update([1.0, 2.0])
acc.update_many([[3.0, None], [None, 4.0], [5.0, 6.0]])

acc.means()                 # [3.0, 4.0]
acc.variance(0)             # 样本方差（ddof=1）
acc.covariance(0, 1)
acc.correlation(0, 1)
acc.covariance_matrix()
acc.pair_count(0, 1)        # 该变量对的有效联合观测数

# 分布式摘要合并不修改输入，可任意嵌套
combined = merge(worker_a, worker_b, worker_c)

# 快照 / 恢复（检查点、跨进程传输）
restored = CovarianceAccumulator.from_dict(acc.to_dict())
```

完整示例见 `examples/basic_usage.py`。

## 算法说明

- 每个变量维护 Welford 一阶矩与 `M2`，每个变量对额外维护共矩 `C = Σ(x-x̄)(y-ȳ)`。
- 所有二阶矩累加均带 Kahan 补偿；合并时保留双方补偿项，使近似结合律误差保持在机器精度量级。
- 并行 Welford 合并公式（`n_a, n_b` 为两侧有效观测数）：
  - `Δ = mean_b - mean_a`
  - `M2 = M2_a + M2_b + Δ² · n_a n_b / (n_a + n_b)`
  - `C  = C_a + C_b + Δx · Δy · n_a n_b / (n_a + n_b)`
- origin 仅用于中心化，合并两侧 origin 不同时自动 rebase；`M2` 与 `C` 平移不变。
- 常数列的机器噪声 `M2` 被阈值识别为零，方差返回 `0.0`、相关系数返回 `NaN`。

## 实测指标

`python3 benchmarks/benchmark.py`（Python 3.14，纯标准库）：

| 场景 | 结果 |
| --- | --- |
| 单次合并延迟 k=2 / 6 / 12 | 0.003 / 0.021 / 0.083 ms（p50），最大 0.34 ms |
| 单次合并延迟 k=30 | p50 0.51 ms，最大 0.75 ms |
| 四种合并顺序协方差最大差异 | 2.1e-14（预算 1e-8） |
| 30% 缺失（k=5, n=3000） | 全部均值 / 协方差有限，与批处理参考一致 |
| 1e15 偏移 + 单位噪声 | 方差相对误差 2.7e-6 |

延迟远低于 15 ms 目标；合并成本为 O(k²)，与行数无关。

## 测试

```bash
python3 -m unittest discover -s tests -v
PYTHONPATH=. python3 benchmarks/benchmark.py
```

测试覆盖：与朴素批处理参考实现一致性（pairwise / listwise）、合并顺序无关性、
合并与单流等价、1e9–1e15 超大偏移、不同 origin 合并、30% 缺失稳定性、
全缺失列、常数列、非有限值拒绝、序列化往返。

