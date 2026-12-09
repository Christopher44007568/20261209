# Reproducible Drift Detector

一个无第三方依赖、常数状态的在线均值漂移检测器。默认配置针对标准化的
平稳标量流：先完成固定热身后冻结基线，再用双向 CUSUM 监控新样本。

## 契约

- 复跑同一数据流，告警索引完全一致。
- 按任意分块大小喂入数据，告警索引完全一致。
- 误报率目标低于 1%；内置基准用 200 条、每条 20,000 点的平稳
  `N(0, 1)` 流验证。
- 在上述平稳高斯基准上，对 `1 sigma` 以上的均值阶跃，检测延迟不超过
  100 个样本。
- 检测器状态只包含固定数量的标量，不随流长度增长。

## 使用

```python
from drift_detector import DriftDetector

detector = DriftDetector()
alarms = []
for index, value in enumerate(stream):
    if detector.update(value):
        alarms.append(index)
```

也可以直接按块处理；返回的是全局样本索引：

```python
from drift_detector import detect_drift

alarms = detect_drift(stream, chunk_size=64)
```

## 算法

1. 前 `warmup=384` 个样本由 Welford 算法估计均值与标准差。
2. 冻结基线，运行两侧 CUSUM：
   - `hi = max(0, hi + z - 0.25)`
   - `lo = max(0, lo - z - 0.25)`
   - 任一统计量达到 `36.0` 时告警。
3. 告警后使用随后的 `relearn=64` 个样本重建基线，避免持续漂移造成连续
   告警风暴，并使同一检测器可以继续发现后续漂移。

计算完全确定，不使用随机数或全局状态，因此告警不依赖运行环境中的随机源。

## 统计范围

默认阈值是在平稳高斯白噪声上调校的。要求更高的误报裕量时可提高
`threshold`；要求更快响应时可在保持误报目标的前提下降低 `threshold`。
重尾、强自相关或分布形状同时变化的流需要重新标定阈值。

热身后的检测延迟统计从阶跃发生位置开始计算。热身前必须提供干净的平稳
数据；若漂移发生在热身期间，基线会被污染，检测无法可靠开始。

## 验证

```bash
python3 -m unittest -v
python3 -m benchmarks.benchmark
```
