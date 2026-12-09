# 流式加权统计库

零第三方依赖的 Python 加权统计组件。`WeightedStats` 在线接收带权重样本，
`WeightedSummary` 是可序列化、可分块合并的结果对象。数值核心采用：

- **Kahan 补偿的权重总和**：即使单个权重比其余权重大十几个数量级，小权重
  也不会在累加中被吞掉；
- **加权 Welford 在线递推 + Chan 并行合并公式**：均值与方差按单遍流式更新，
  分块结果按代数恒等式合并，避免 `sum(x*w)`/`sum(x²*w)` 相减导致的灾难性
  抵消；
- **稳定 ID 去重**：`update_id` 与 `chunk_id` 重复时只生效一次，重试与
  重放不会产生二次影响。

## 需求对应

| 约束 | 实现与验证 |
| --- | --- |
| 接收权重与样本，生成可分块合并结果 | `WeightedStats.update/update_many` 流式累加；`WeightedSummary.from_records` 生成分块摘要，`merge_summaries` 并行合并 |
| 空权重 | 零权重样本计入 `zero_weight_count`/`observation_count`，但不改变任何统计量；全零/空流的 `mean`、`variance` 为 `None` |
| 重复更新无二次影响 | 相同 `update_id` 再次 `update` 返回 `False` 且状态不变；相同 `chunk_id` 在 `merge_summaries`/`merge_many` 中只合并一次 |
| 极大权重误差 ≤ 0.1% | 覆盖主权重 `1e9..1e18`、尾权重低至 `1e-9` 的 4 个场景；30 个场景实测最大相对误差 `7.13e-12`，远低于 `0.001` |
| 批合并延迟 < 20 ms | 1024 个摘要对象合并 p99 约 `0.4 ms`、最大 `< 0.6 ms`；2048 个 p99 `< 1.1 ms`；JSON 字典批合并 p99 同样远低于预算 |

以上数字由 `bench/validate_weighted.py` 生成并写入
`artifacts/weighted_validation.json`。延迟为共享容器、Python 3.14 下的本机
观测值。

## 快速使用

```python
from weightedstats import WeightedStats, WeightedSummary

# 在线累加（update_id 保证重试幂等）
stats = WeightedStats()
for event in event_stream:
    stats.update(event.value, event.weight, update_id=event.id)

print(stats.mean, stats.variance, stats.minimum, stats.maximum)

# 分块统计：各 worker 独立生成摘要
chunks = [records[i:i + 1000] for i in range(0, len(records), 1000)]
summaries = [
    WeightedSummary.from_records(chunk, chunk_id=f"chunk-{index}")
    for index, chunk in enumerate(chunks)
]

# reducer 合并；重复传入同一 chunk_id 自动跳过
merged = WeightedSummary.merge_summaries(summaries + summaries)

# 摘要可 JSON 序列化后跨进程/跨节点传输
payload = merged.to_dict()
restored = WeightedSummary.from_dict(payload)
```

## API 摘要

- `WeightedStats.update(value, weight=1.0, update_id=None) -> bool`：加入一条
  加权样本，返回是否实际生效；权重必须为有限非负数，样本值必须有限。
- `WeightedStats.update_many(records)`：批量接收 `(value, weight)`、
  `(value, weight, update_id)` 元组或同名键的映射，返回实际生效条数。
- `WeightedStats.merge_summary(summary)` / `merge_many(summaries)`：把分块
  摘要并入当前流，按 `chunk_id` 去重。
- `WeightedStats.snapshot(chunk_id=None)`：生成独立的可合并快照。
- `WeightedSummary.from_records(records, chunk_id=None)`：单遍构建分块摘要。
- `WeightedSummary.merge_summaries(summaries)`：并行合并多个摘要（支持对象或
  `to_dict()` 字典），重复 `chunk_id` 只计一次。
- 只读属性：`total_weight`、`mean`、`variance`、`stddev`、`minimum`、
  `maximum`、`observation_count`、`zero_weight_count`。

## 验证

```bash
make test     # 12 个单元测试，覆盖正确性、幂等、合并、序列化、非法输入
make bench    # 30 个验收场景 + 3 组批合并延迟，写入 artifacts/
make compile  # 字节码编译检查
```

参考实现使用 `math.fsum` 独立计算加权均值与方差，验收场景覆盖随机流
（120/500/1200/3000 条）、空流、纯零权重、混合零权重、重复 `update_id`、
重复分块合并、流式 builder 重放、`1e9..1e18` 极大权重比、仿射缩放平移、
JSON 往返、嵌套合并结合律与流中途快照。
