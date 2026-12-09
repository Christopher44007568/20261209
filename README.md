# sse_resume

SSE（Server-Sent Events）续传解码库：增量解码、断线重连、消息精确一次消费。

## 功能

- **增量解码**：`SSEDecoder.feed()` 接受任意切分的字节块，半帧（跨 chunk 的
  行、拆开的 CRLF）会缓存到完整后再派发。
- **完整 SSE 语义**：注释行（`: ...` 心跳）、多行 `data:`（以 `\n` 连接）、
  事件 ID（`id:`，跨事件保持）、自定义 `event:` 类型、`retry:` 指令。
- **精确一次**：`ResumeClient` 按事件 ID 去重，重叠重放只会被跳过一次；
  每条消息至多消费一次。
- **低开销续传**：重连时携带 `Last-Event-ID` 游标，服务器只补发缺失事件，
  恢复流量不超过缺失内容的 1.2 倍。

## 用法

```python
from sse_resume import EventLog, ResumeClient, SimulatedLink

log = EventLog()
for i in range(100):
    log.append(f"payload-{i}")

client = ResumeClient()
link = SimulatedLink(log, rtt_ms=20, chunk_size=7)

for chunk in link.stream_from(""):          # 首次订阅
    client.ingest(chunk)

# 连接断开……重连时带上游标，只补发缺失事件
for chunk in link.stream_from(client.last_event_id):
    client.ingest(chunk)
```

## 测试与基准

```bash
python3 -m unittest discover -s tests   # 16 个单元测试
python3 benchmarks/run_benchmark.py     # 90 个重连场景 + 吞吐基准
```

基准 SLO（见 `artifacts/benchmark.json`）：

- 重连延迟 p90 ≤ 2000 ms（实测约 120 ms）
- 恢复流量 ≤ 缺失内容的 1.2 倍（实测约 1.08）
- 全部场景消息精确一次、顺序正确
