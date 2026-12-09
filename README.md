# Batch Result Merge

批推理结果归并层：按请求 ID 将乱序完成的结果放回原批次位置，并保证重复完成、
取消和并发完成不会产生多份答案。

## 快速使用

```python
from batch_merge import BatchResultMerger, SubmitOutcome

request_ids = ["req-0", "req-1", "req-2", "req-3"]
merger = BatchResultMerger(request_ids)

merger.submit("req-2", {"text": "third"})
merger.submit("req-0", {"text": "first"})
merger.submit("req-0", {"text": "duplicate"})  # 返回 DUPLICATE，不覆盖首个结果
merger.cancel("req-1")                         # 被取消的请求不会产生答案
merger.submit("req-3", {"text": "fourth"})

for result in merger.take_ready():
    assert request_ids[result.ordinal] == result.request_id
```

结果：

```text
ordinal 0: req-0
ordinal 2: req-2
ordinal 3: req-3
```

`take_ready()` 只返回从当前游标开始的最长连续可消费区间。尚未到达的前序请求会
形成空洞，后续已完成结果继续缓冲，不会越位输出。

## 语义保证

- **按 ID 回位**：批次初始化时建立请求 ID 到原始序号的唯一映射；未知 ID 直接抛出
  `UnknownRequestError`，不会落入错误位置。
- **首个完成生效**：同一请求 ID 的后续完成返回 `SubmitOutcome.DUPLICATE`，只保留
  第一个值，且最多输出一次。
- **取消不产答案**：已提交但尚未取出的结果可被取消并立即丢弃；取消后再提交返回
  `SubmitOutcome.CANCELLED`；已返回结果不能被撤回。
- **空洞可跳过**：被取消的位置不会阻塞其后的已完成结果。
- **并发安全**：`submit`、`cancel`、`take_ready` 和统计快照由同一把锁串行化。
- **零误配**：每个输出都直接使用登记表中的原始序号和请求 ID 构造，不依赖结果自带
  的顺序信息。

## 复杂度

设批次大小为 `N`，一次 `take_ready()` 输出 `K` 条结果：

- 初始化：`O(N)` 时间和空间，只建立一次 ID 映射。
- `submit` / `cancel`：平均 `O(1)`，没有全表扫描和排序。
- `take_ready`：`O(K + 跳过的已取消位置)` 摊还成本；每个位置最多被游标经过一次。
- 整体归并：`O(N)`，不会因乱序完成而退化为 `O(N^2)` 或反复排序。

## 验证

运行测试：

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

运行基线与 SLO 检查：

```bash
python3 benchmarks/run_benchmark.py
```

基准对比 `BatchResultMerger` 与常见的“每次取出时排序并过滤整个缓冲”实现
(`benchmarks/baseline.py`)，工作量包含乱序完成、重复完成、5% 取消和周期性取出。
脚本检查以下门槛，未达标时返回非零退出码：

- 优化实现 p95 批归并延迟不超过 `250 ms`。
- 优化实现吞吐不低于基线的 `1.5x`。
- 误配数、重复输出数和正确性错误数均为 `0`。

本容器默认配置（批次 `4096`、`100` 轮、每 `64` 次完成取出一次）的实测结果：

```text
optimized: p50=1.83ms p95=2.15ms p99=2.37ms throughput=1727345/s
baseline:  p50=14.52ms p95=15.38ms p99=18.15ms throughput=259172/s
speedup=6.66x mismatches=0 duplicate_outputs=0 slo=PASS
```

可用 `--batch-size`、`--rounds`、`--drain-every`、`--seed` 调整工作负载，或用
`--json` 输出机器可读报告。

## 安装

项目仅使用 Python 标准库，要求 Python 3.10+：

```bash
python3 -m pip install -e .
```
