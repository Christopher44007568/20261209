# 20261209

Repository initialized for 20261209.

## online_metrics — 在线分类指标库

独立组件（纯标准库，无第三方依赖），对标签事件流做增量、精确一次
（exactly-once）的准确率 / 精确率 / 召回率统计。正确处理**迟到标签**、
**乱序提交**、**重复提交**与**标签更正**，最终结果与一次性批处理完全一致。

### 设计要点

- **事件模型**（`online_metrics/events.py`）：每条提交是携带唯一 `seq`
  的 `LabelEvent`。更正事件通过 `replaces=(old_true, old_pred)` 引用被
  取代的旧标签，以可交换的增量（-旧 +新）应用，因此与到达顺序无关；
  `y_true=None` 的更正即撤回（retraction）。
- **精确一次**（`core.SequenceDedup`）：高水位线 + 固定大小位图窗口，
  内存占用恒定，不随事件数增长。窗口须大于最大乱序距离（默认 65536）。
- **O(1) 更新**（`core.OnlineMetricsTracker`）：状态 = C×C 混淆矩阵 +
  类别索引 + 定长去重窗口，**只随类别数增长**，与样本数、事件数无关。
- **指标单一定义**（`report.compute_metrics`）：在线与批处理共用同一
  指标函数，从结构上杜绝漂移；任何漂移都会使基准运行直接失败。
- **延迟刷新**（`report.ReportRefresher`）：报表按事件间隔延迟刷新，
  每份快照携带 `data_version` 与事件摘要（XOR-SHA256，顺序无关），
  随数据版本变化且可追溯；`staleness` 显式暴露未反映的事件数。
- **崩溃恢复**（`journal.py`）：追加式事件日志 + 原子快照；恢复后
  重放日志尾部，指标与一次性批处理完全一致，且恢复前已应用事件的
  重复投递仍被拒绝。
- **边缘助手**（`edge.Submitter`）：把原始观测流（含重复上报、改标）
  转成良构事件；每样本状态留在边缘，不计入组件状态预算。

### 使用

```python
from online_metrics import OnlineMetricsTracker, ReportRefresher, Submitter

submitter = Submitter()
tracker = OnlineMetricsTracker()
reports = ReportRefresher(tracker, interval=100)   # 允许延迟刷新

for sample_id, y_true, y_pred in stream:
    event = submitter.submit(sample_id, y_true, y_pred)  # 改标自动产生更正事件
    if event is not None:
        tracker.apply(event)          # 重复投递返回 False，不重复计数
        reports.maybe_refresh()

report = reports.refresh()            # data_version + digest 可追溯
print(report.metrics["accuracy"], report.metrics["macro"])
```

### 验证

```bash
python3 -m unittest discover -s tests   # 17 个测试
python3 benchmark.py                    # 写入 artifacts/benchmark.json
```

基准（1600 样本 / 8 类，含 5% 迟到、8% 重复、~4% 更正、乱序送达）：
在线吞吐约为“每次更新全量重算”基线的 **70 倍以上**（要求 ≥2 倍），
`metrics_identical=true`；状态大小在 8 类时恒定约 0.9 KB，与事件数无关，
随类别数增长（64 类约 9 KB）。
