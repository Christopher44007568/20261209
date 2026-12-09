# 标准化指标组件

零依赖 Python 实现，提供批量标准化和固定窗口流式标准化。组件针对零方差、
极小/极大数值尺度、常量窗口和长期运行场景做了数值稳定处理。

## 使用

```python
from standardized_metric import StandardizedMetric, standardize

batch_scores = standardize([1.0, 2.0, 3.0, 4.0])

metric = StandardizedMetric(window_size=128)
score = metric.update(3.14)  # 最新值在当前窗口内的标准化分数
```

- `standardize(values)` 对一批有限数值做标准化，返回等长分数列表。
- `standardize_last(values)` 只返回最后一个值的标准化分数。
- `StandardizedMetric(window_size).update(value)` 追加一个值并返回该值的分数。
- `metric.push(value)` 是 `update` 的别名；`metric.values()` 返回当前窗口快照。

## 数值语义

- 计算前先按窗口最大绝对值缩放，避免 `1e-300` 或 `1e300` 级别输入导致中间量
 下溢或上溢。
- 方差为零、单元素窗口或全零窗口返回有限值 `0.0`，不会产生 `NaN`/无穷。
- 对所有值乘以同一个正数，标准化结果和排序保持不变。
- 输入必须有限；`NaN`、正负无穷和创建参数不合法时抛出异常。

流式路径使用固定容量线段树保存 Chan 并行矩聚合，每次更新以 O(log N) 最坏
耗时完成，不通过“减去旧值”维护方差，因此常量窗口和极小波动不会发生灾难性
抵消。状态大小只取决于配置的窗口容量，不随运行历史增长。

## 验证

```bash
python3 -m unittest discover -s tests -v
python3 benchmarks/benchmark_update.py
```
