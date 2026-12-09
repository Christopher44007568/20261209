# 20261209

Repository initialized for 20261209.

## 模型评分校准聚合器

`calibration_aggregator` 将模型预测分数与二分类标签增量聚合到分数桶中，
支持桶边界变更、空桶填充和重复样本去重，并输出单调的校准率。仅依赖
Python 标准库（3.10+）。

### 桶与样本语义

- 桶为左闭右开区间 `[lo, hi)`，最后一个桶在右端点闭合，即 `[lo, hi]`。
- 样本按 `sample_id` 去重：重复 ID 执行 upsert，先撤销旧贡献再计入新贡献，
  永远不会重复计数；支持任意可哈希 ID（包括 `0`、`""`、`None`）。
- 分数超出边界范围抛 `ValueError`；标签必须是 `0` 或 `1`。
- 边界必须是严格递增序列，至少包含两个边。

### 边界变更与空桶

- `set_boundaries` 保留全部样本，仅按新边界重放并重建每桶的
  计数、分数和、标签和。
- 重放使用内联二分定位与局部变量绑定，10 万样本下 p95 约 14 ms。
- 空桶没有经验证据，按最近的非空锚点填充：
  内部空桶在相邻锚点之间线性插值，首尾空桶用最近锚点常数填充。

### 单调性与校准误差

- 非空桶先计算经验正例率，再用加权 PAVA（池化相邻违例）得到非递减的
  校准率；空桶在保序锚点之间插值，因此整体单调违例恒为零。
- ECE 只统计非空桶，按样本量加权：
  `sum(n_i * |empirical_rate_i - mean_score_i|) / N`。
- 无样本时校准率与 ECE 返回 `NaN`，不计为单调违例。

### 用法

```python
from calibration_aggregator import CalibrationAggregator

agg = CalibrationAggregator([0.0, 0.25, 0.5, 0.75, 1.0])
agg.add_sample("row-1", score=0.12, label=0)
agg.add_sample("row-1", score=0.18, label=1)  # 替换，不重复计数
agg.set_boundaries([i / 10 for i in range(11)])  # 边界变更

for row in agg.bucket_stats():
    print(row.index, row.count, row.calibrated_rate)
print(agg.expected_calibration_error(), agg.monotonicity_violations())
```

### 测试与基准

```bash
python3 -m unittest discover -s tests          # 16 个单元/属性测试
python3 benchmarks/bench_aggregator.py         # p95 延迟断言 < 20 ms
```

验收结果（本机，10 万样本；计时区间关闭 GC 以排除回收抖动）：

| 更新路径 | p50 | p95 | p99 |
| --- | --- | --- | --- |
| 样本 upsert | 0.0003 ms | 0.0011 ms | 0.021 ms |
| 统计快照 | 0.007 ms | 0.008 ms | 0.018 ms |
| 边界重放 | 8.8 ms | 10.6 ms | 12.6 ms |

合成的良好校准数据（10 桶 × 2 万样本）ECE < 1%，所有边界配置下
单调违例为 0；随机突变测试将增量结果与暴力重算逐桶比对一致。
