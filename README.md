# 批量 Beam Search 执行器

面向乱序请求 ID、可取消、平局确定的批量 beam search，纯 Python 标准库实现，无第三方依赖。
单请求基线与批量执行器共用同一套扩展/剪枝原语，因此每个请求的结果与单请求执行逐位一致。

## 需求与验收

| 需求 | 实现方式 | 验证 |
| --- | --- | --- |
| 乱序 ID | `request_id` 支持任意可哈希值（int/str/tuple/None），无需有序或连续；结果始终按原始 ID 索引，与输入顺序、波次调度无关 | `tests/test_ordering.py` 覆盖乱序、逆序、混合类型与重复 ID 拒绝 |
| 取消 | `CancelToken` 或任意 `should_cancel(request_id)` 回调，在每个 step 边界检查；取消的请求不出现在结果中且不影响其他请求；支持跨线程 | `tests/test_cancellation.py` 覆盖预取消、运行中取消、整批取消、线程取消与隔离性 |
| 平局 | 先按累计对数概率降序，分数相同按 token 序列字典序，完全确定性；单请求与批量共用同一 top-k 原语 | `tests/test_ordering.py` 用 `FixedLogitsScorer` 构造完全平局/部分平局 |
| 每请求结果与单请求一致 | 两条路径都调用 `search.expand_and_prune` / `finalize`，相同 logits 下浮点分数与文本序列逐位相等 | `tests/test_correctness.py` 跨多种 beam 宽度、步数、波次/微批配置断言精确相等 |
| 分数与文本对齐 | `BeamResult.sequences[k]` 与 `scores[k]` 一一对应，按分数降序排列 | `tests/test_correctness.py::test_scores_and_text_are_aligned_and_sorted` |
| 吞吐 ≥ 基线 1.8 倍 | 每个 step 将一个波次内所有活跃 beam 合并为一次 `score_many`，摊薄 scorer 的固定 dispatch 开销 | `benchmarks/bench.py` 实测稳定约 2.2–2.5× |
| 内存 ≤ 原实现 1.25 倍 | 波次（wave）限制同时驻留的请求数，默认 `max_active_requests=2`；候选用大小为 beam_width 的有界 top-k 堆流式剪枝，不物化整份 B×V 候选 | `tests/test_memory.py` 与 benchmark 实测约 1.15× |

## 目录结构

- `batch_beam/types.py`：`Beam`、`Request`、`BeamResult` 数据类型。
- `batch_beam/scorer.py`：`Scorer` 协议、确定性 `ToyLanguageModelScorer`（单条/批量 logits 逐位一致，显式建模 dispatch/prefix 成本）与 `FixedLogitsScorer`。
- `batch_beam/search.py`：共享原语 `log_softmax`、流式有界 top-k 的 `expand_and_prune`、`finalize`，所有平局规则集中于此。
- `batch_beam/baseline.py`：`BaselineBeamSearch`，每个 beam 一次 scorer 调用的单请求参考实现。
- `batch_beam/executor.py`：`BatchBeamSearch`（波次 + 微批 + 单步批量评分）与 `CancelToken`。
- `tests/`：正确性、乱序/平局、取消、内存上限、scorer 一致性测试。
- `benchmarks/bench.py`：吞吐与内存基准，未达 1.8×/1.25× 目标时以非零码退出。
- `examples/usage.py`：乱序 ID、取消与基线对齐的端到端示例。

## 使用方式

```python
from batch_beam import BatchBeamSearch, CancelToken, Request, ToyLanguageModelScorer

requests = [
    Request(request_id="zeta", prompt=(1, 2), beam_width=3, max_new_tokens=6, eos_token_id=0),
    Request(request_id=42,     prompt=(3, 0, 2), beam_width=4, max_new_tokens=5, eos_token_id=0),
]

results = BatchBeamSearch(ToyLanguageModelScorer(vocab_size=18)).run_all(requests)
top_sequence = results["zeta"].sequences[0]
top_score    = results["zeta"].scores[0]

# 取消：传入回调或 CancelToken
token = CancelToken()
token.cancel(42)                       # 取消单个请求；token.cancel() 取消整批
results = BatchBeamSearch(ToyLanguageModelScorer(vocab_size=18)).run_all(
    requests, should_cancel=token,
)
```

## 运行测试与基准

```bash
python3 -m unittest discover -s tests -v
python3 benchmarks/bench.py
python3 examples/usage.py
```

## 设计要点

- **单请求/批量同源**：基线与批量执行器只在“如何发起 scorer 调用”上不同，扩展、log-softmax、top-k 剪枝和平局排序都走 `search.py` 的同一函数，保证逐位一致而不是“近似一致”。
- **波次换内存**：批量天然要同时持有所有请求的 beam。`max_active_requests` 把批次切成波，波内仍按 step 全局合并评分，波结束即释放该波状态；任何波次大小都不改变假设，只改变内存/吞吐权衡。
- **有界 top-k 堆**：候选逐个生成并压入容量为 beam_width 的最小堆，避免一次性分配 B×V 个候选及其 token 元组；只有真正进入 top-k 的候选才物化扩展序列。
- **成本模型**：`ToyLanguageModelScorer` 用确定性 CPU 忙等模拟真实后端“每次调用固定 dispatch 成本 + 每个前缀 prefix 成本”。批量不减少前缀计算量，只消除重复 dispatch，这正是吞吐提升的来源，也让基准可复现、不依赖睡眠或第三方库。
- **取消边界**：取消只在 step 边界生效，绝不会在一次扩展中途丢弃状态，因此存活请求的 beam 与无取消时完全相同。
- **数值确定**：`log_softmax` 用 `math.fsum` 做归一化，平局回退到 token 元组的字典序，结果不依赖对象身份或字典迭代顺序。
