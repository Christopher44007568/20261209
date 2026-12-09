# 模型集成一致性组件

零依赖、线程安全的 Python 组件，用于汇总多个模型成员的类别概率、弃权和
版本信息，输出可复现的一致度、分歧度及明确的完成状态。成员提交可以乱序、
重复、缺失或跨版本切换，最终状态只取决于已接收报告集合，不取决于到达顺序。

## 能力

- 每位活跃成员只保留最高版本的一份胜出报告，状态内存为 `O(M * K)`。
- 精确重复提交为幂等 no-op；同版本冲突按 SHA-256 摘要确定性仲裁。
- 低版本报告永远不能覆盖已到达的高版本结果。
- 支持等待迟到成员到截止时间；未到齐时输出 `partial`，不冒充完整结果。
- 缺失成员与弃权成员分开统计，不会把缺报当作弃权。
- 同构求和、规范排序和 12 位小数输出保证相同输入集合得到相同 JSON。
- 线程安全，可在提交线程与快照线程之间并发使用。

## 安装与运行

```bash
python -m pip install .
```

也可以直接从源码目录运行：

```bash
PYTHONPATH=. python -m ensemble_consistency input.json
PYTHONPATH=. python -m unittest discover -s tests -v
PYTHONPATH=. python benchmarks/benchmark.py --members 256 --labels 128
```

要求 Python 3.10 及以上，无第三方运行时依赖。

## 库接口

```python
from ensemble_consistency import EnsembleAggregator

aggregator = EnsembleAggregator(
    member_ids=["model-b", "model-a", "model-c"],
    labels=["yes", "no"],
    consistency_threshold=0.8,
)

aggregator.submit("model-a", 2, {"yes": 0.80, "no": 0.20})
aggregator.submit("model-b", 2, {"yes": 0.60, "no": 0.40})
aggregator.submit("model-c", 1, abstain=True)

snapshot = aggregator.snapshot()                   # 立即快照
snapshot = aggregator.snapshot(wait_seconds=0.05)  # 最多等待 50 ms
print(snapshot.to_dict())
```

概率可以使用 `{label: probability}` 映射，也可以使用与聚合器标签顺序一致的
数值序列。概率必须有限、非负且总和为正；内部会按规范顺序归一化。成员 ID
和标签都会先按字典序排序，因此构造参数中的顺序不影响结果。

`submit()` 返回 `SubmissionResult`，其 `status` 取值为：

| 状态 | 含义 | 是否改变状态 |
| --- | --- | --- |
| `accepted` | 首报、更高版本或同版本摘要胜出 | 是 |
| `duplicate` | 完全相同内容的重复提交 | 否 |
| `conflict_ignored` | 同版本冲突但摘要不是最小者 | 否 |
| `stale` | 版本低于当前保留版本 | 否 |
| `unknown_member` | 成员不在活跃成员列表中 | 否 |

`version` 必须是非负整数，只能随成员发布前进；不要用本地时间或随机值代替。
版本比较采用整数大小，不采用到达时间。

## CLI 输入

```json
{
  "members": ["model-a", "model-b", "model-c"],
  "labels": ["yes", "no"],
  "consistency_threshold": 0.8,
  "reports": [
    {"member_id": "model-a", "version": 2,
     "probabilities": {"yes": 0.8, "no": 0.2}},
    {"member_id": "model-b", "version": 2,
     "probabilities": {"yes": 0.6, "no": 0.4}},
    {"member_id": "model-c", "version": 1, "abstain": true}
  ]
}
```

```bash
PYTHONPATH=. python -m ensemble_consistency --pretty input.json
cat input.json | PYTHONPATH=. python -m ensemble_consistency
```

CLI 输出字段包括：

- `completion_status`: `complete`、`partial` 或 `empty`。
- `deadline_exhausted`: 是否因截止时间耗尽而返回部分结果。
- `member_summary`: 活跃、已报、参与、弃权、缺失数量、覆盖率和版本偏斜。
- `versions`: 每位已报成员的当前保留版本。
- `consensus`: 一致度状态、分数、阈值及最高平均概率标签。
- `divergence`: 规范化的广义 JS 分歧度和平均总变差距离。
- `probabilities`: 非弃权成员的平均概率。
- `members`: 每位成员的胜出报告。

JSON 输出使用规范排序和固定精度，同一报告集合即使提交顺序不同，文本输出也
相同（前提是不存在仍在等待中的并发写入）。

## 一致度与分歧度

设非弃权、且当前版本报告可用的成员数为 `n`，类别数为 `K`，第 `i` 个成员的
概率向量为 `p_i`，平均向量为：

```text
p_bar = (1 / n) * sum(p_i)
```

一致度与分歧度使用两个不同的诊断量：

```text
mean_total_variation = (1 / n) * sum(0.5 * sum(|p_i[k] - p_bar[k]|))
consistency_score    = 1 - mean_total_variation

normalized_js = (H(p_bar) - (1 / n) * sum(H(p_i))) / log(K)
```

其中 `H` 是 Shannon 熵。`consistency_score` 衡量各成员到平均分布的平均距离，
`normalized_js` 是归一化广义 Jensen-Shannon 分歧度，两者都在 `[0, 1]` 内。
弃权报告不进入平均概率和指标分母，但仍计入 `abstained_count` 和
`abstention_rate`；缺报只进入 `missing_members`，不会被当作弃权。

一致度状态规则：

| `consensus.status` | 条件 |
| --- | --- |
| `insufficient` | 参与成员少于 2 个，无法衡量跨成员一致性 |
| `unanimous` | 参与成员不少于 2 个且平均总变差不超过 `1e-12` |
| `consistent` | `consistency_score >= consistency_threshold` |
| `divergent` | `consistency_score < consistency_threshold` |

默认阈值为 `0.8`。即使发生部分超时，仍会基于已参与成员输出上述状态，并同时
通过 `completion_status=partial` 和 `deadline_exhausted=true` 标明结果不完整。

## 版本与确定性

状态转移规则如下，与提交顺序无关：

1. 某成员尚无报告时，接受其任意非负版本。
2. 收到更高版本时，用新报告完整替换旧报告。
3. 收到更低版本时，返回 `stale`，不改变当前状态。
4. 收到同版本的完全相同载荷时，返回 `duplicate`，不改变状态。
5. 收到同版本的不同载荷时，比较规范载荷的 SHA-256 摘要，保留摘要字节序
   更小者。重复的冲突载荷因此也收敛到同一胜出报告。

规范载荷包含成员 ID、版本、弃权标记、按标签字典序排列的概率以及浮点数的
十六进制表示。聚合时成员也按字典序排列，概率和熵使用 `math.fsum` 补偿求和。
最终 JSON 将数值固定到 12 位小数。因此，相同活跃成员集合和相同最终报告集合
会产生相同文本输出，不依赖字典哈希随机化、线程调度或到达顺序。

## 截止时间与完成状态

- `snapshot()`：立即返回当前状态，不等待。
- `snapshot(wait_seconds=x)`：最多等待 `x` 秒，所有活跃成员到齐即提前返回。
- `snapshot(deadline=t)`：等待到单调时钟绝对时间 `t`，通常取
  `time.monotonic() + 超时`。

| `completion_status` | 含义 |
| --- | --- |
| `empty` | 尚无任何成员报告 |
| `partial` | 至少一个活跃成员缺报 |
| `complete` | 所有活跃成员都有报告（弃权也算已报告） |

`deadline_exhausted` 只有在传入截止时间、且返回时仍未到齐才为 `true`。
截止后迟到的报告不会被丢弃，但不会改写已经返回的不可变快照；下一次快照会
包含它。旧版本报告即使在截止时间后到达，仍会被版本门禁拒绝。

## 内存与性能

持久状态对每位活跃成员只保留一个 `_WinningReport`，即版本、弃权标记、长度
为 `K` 的概率向量和摘要。重复提交、历史版本和冲突载荷均不会追加保留：

```text
persistent state = O(M * K)
snapshot temporary allocations = O(M * K)
```

因此状态大小只与活跃成员数和标签数有关，与提交次数无关。`retained_report_count`
可直接断言该上界：它永远不超过活跃成员数。

本机 Python 3.14 实测（`snapshot()` 聚合不含 JSON 序列化）：

| 配置 | p50 | p95 | p99 | 保留报告 |
| --- | --- | --- | --- | --- |
| 64 成员 × 32 标签 | 0.18 ms | 0.25 ms | 0.32 ms | 64 |
| 256 成员 × 128 标签 | 2.43 ms | 3.10 ms | 3.37 ms | 256 |
| 1024 成员 × 16 标签 | 2.65 ms | 6.50 ms | 8.86 ms | 1024 |

复现命令：

```bash
PYTHONPATH=. python benchmarks/benchmark.py \
  --members 256 --labels 128 --iterations 200 --json
```

基准脚本默认以 `30 ms` 为 p95 门槛，超过时返回非零退出码。具体延迟仍取决于
硬件和 Python 版本；组件本身没有 I/O、锁内指标计算或历史状态扫描。

## 测试覆盖

`tests/test_aggregator.py` 覆盖：乱序及重复提交的逐字节输出一致性、同版本冲突
仲裁、精确重复幂等、高低版本竞争、版本偏斜、缺失与弃权区分、全弃权、空状态、
一致/分歧分类、部分超时和迟到成员唤醒。运行：

```bash
PYTHONPATH=. python -m unittest discover -s tests -v
```

Repository initialized for 20261209.
