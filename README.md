# toolstream

一个零依赖的 Python 工具调用流组装库。它接收交错到达的 `id`、`name` 和
`arguments` 片段，允许任意字段或参数被拆到单个字符，最终按调用返回完整对象。

## 核心约束

- 路由键是上游分配的稳定 `slot`（例如流式 API 的 `index`），不是尚在拼接中的 `id`。
  同一时刻一个 `slot` 只能对应一个活跃调用；该调用完成后，槽位可供下一次交互复用。
- 每个字段的片段按到达顺序拼接；跨字段、跨调用可以完全交错。
- 只有调用显式 `finish()` 时才解析 JSON。解析成功后缓冲区立即删除，不保留完成历史。
- 活跃内存为 `O(活跃调用数 + 活跃片段内容)`；已结束调用不会累积在组装器中。

## 使用

```python
from toolstream import Fragment, ToolCallAssembler

assembler = ToolCallAssembler()

# 这些片段属于同一调用；字段到达顺序和字符切分位置都可以任意。
assembler.feed(7, "arguments", '{"city":"Par')
assembler.feed(7, "id", "call_")
assembler.feed(7, "name", "get_weather")
assembler.feed(7, "arguments", 'is"}')
assembler.feed(7, "id", "a")

call = assembler.finish(7)
assert call.id == "call_a"
assert call.name == "get_weather"
assert call.arguments == {"city": "Paris"}
assert call.arguments_text == '{"city":"Paris"}'
```

也可以直接传入不可变片段对象：

```python
from toolstream import Fragment

assembler.feed_fragment(Fragment(slot=3, field="name", text="look"))
assembler.feed_fragment(Fragment(slot=3, field="name", text="up"))
```

`field` 只接受 `"id"`、`"name"`、`"arguments"`。空字符串片段和任意长度的片段都合法。
`arguments` 必须是完整 JSON；空参数文本按 `{}` 处理。若完成时 JSON 尚未完整，
会抛出 `ArgumentsError`，缓冲区保留，可继续喂入剩余片段后重试。

## 完成与释放

- `finish(slot)`：校验并返回单个 `ToolCall`，成功后才释放该调用。
- `finish_all()`：原子完成全部活跃调用；任一调用不合法时不删除任何缓冲区。
- `discard(slot)` / `discard_all()`：放弃调用并立即释放内存。
- `close()`：完成全部活跃调用并关闭组装器；`abort()`：直接释放并关闭。
- 支持上下文管理器；正常退出时等价于 `close()`，异常退出时等价于 `abort()`。

`ToolCall.as_dict()` 默认输出 `{"id", "name", "arguments"}`；传入
`include_slot=True` 可附带路由槽位。

## 验证

```bash
python3 -m unittest discover -s toolstream/tests -v
python3 -m benchmarks.bench_interleaved
```

基准每次交互包含 8 个并发调用，所有字段逐字符拆分并随机交错，测量组装耗时：

```text
rounds=100 calls_per_round=8
under_150ms=100/100 (required 95)
min=0.195ms p50=0.212ms p95=0.374ms max=1.152ms
```

具体数值随机器变化；测试要求 100 次中至少 95 次在 150 ms 内完成。
