# http_chunked

纯标准库实现的 HTTP/1.1 分块传输编码（RFC 9112）增量解码器。输入可以在
任意字节边界切割：块长度行、分块扩展（chunk extension）、数据负载和尾部
字段（trailer）跨多个 feed 时，解析结果与一次性解码逐字节一致，错误类型也
不随切点变化。

## 契约

| 指标 | 实现与验收 |
| --- | --- |
| 任意字节边界 | 逐字节、逐切点、随机分块均与整段解码结果一致 |
| 块长度 | 十六进制大小写均可，拒绝空值、非十六进制字节与 64 位溢出 |
| 分块扩展 | `;key=value` 等扩展被跳过并计数，不进入负载 |
| 尾部字段 | 收集为 `(name, value)` 字节对，去除字段值两侧空白 |
| 行结束 | 严格要求 CRLF，裸 CR/LF 报 `InvalidLineEnding` |
| 截断 | 流提前结束在 `finish()` 统一报 `TruncatedStream`，前缀稳定 |
| 峰值临时内存 | 解析器工作内存 `< 64 KiB`，与总流大小无关 |
| 吞吐 | 64 MiB / 4 KiB 分块基准约 `1500 MiB/s`，门槛 `300 MiB/s`（3 倍） |

## 使用

```python
from http_chunked import ChunkedDecoder, decode, encode

# 一次性解码
payload, trailers = decode(b"5\r\nhello\r\n6\r\n world\r\n0\r\n\r\n")
assert payload == b"hello world"

# 推式接口：网络包、消息队列、异步回调都适用
decoder = ChunkedDecoder()
chunks = [b"5\r", b"\nhel", b"lo\r", b"\n0\r\n", b"\r\n"]
output = b"".join(decoder.feed(chunk) for chunk in chunks)
decoder.finish()
assert output == b"hello"

# 带扩展和尾部字段
wire = b"4;name=v\r\nwiki\r\n0\r\nETag: abc\r\n\r\n"
payload, trailers = decode(wire)
assert payload == b"wiki" and trailers == [(b"ETag", b"abc")]
```

`feed()` 只返回当前已经确认的负载字节，未完成的行或分块尾部保留在解析器
内部；`finish()` 校验流是否正常终止。便捷函数 `iter_chunks()` 消费 wire
字节片段的可迭代对象，`iter_file()` 从路径或二进制文件对象流式读取。

## 有界内存

解析器只保留每个 feed 末尾尚未成形的部分，不缓存任何已完成的分块或行：

- 块长度行和尾部字段按行扫描，只保留未遇到 CRLF 的尾部，并受
  `max_line_size` / `max_trailer_size` 限制。
- 数据状态按声明的 `chunk-size` 消费字节；帧标记 CRLF 跨 feed 时保留至多
  一个待定 CR，绝不把它误判为负载。
- 已输出的负载立即交还给调用方，解析器内部不累积完整消息体。

因此解析器临时内存为 `O(feed 大小 + 当前未完成行)`，与流总长度无关。
1 MiB 与 16 MiB 输入的 `tracemalloc` 峰值基本相同（约 33 KiB）。

## 错误稳定性

结构性错误（坏块长度、裸 LF、畸形尾部字段）在任意切点都会抛出同一异常类型；
分块短于声明长度这类只有在流结束时才能定论的情况，统一在 `finish()` 报
`TruncatedStream`，且各切点已产出的负载前缀完全相同。进入失败状态后
解析器不再接受输入（粘滞错误），避免对坏流产生不一致的后续结果。

## 验证

```bash
python3 -m unittest discover -s tests -v
python3 -m http_chunked
PYTHONPATH=. python3 benchmarks/benchmark.py --json
```

测试覆盖逐字节喂入、每个二分切点、随机分块、CR/LF 密集负载、负载以 CR
结尾、CRLF 跨 feed、分块扩展、尾部字段、64 位块长度、溢出、截断、粘滞
错误状态以及有界内存。基准输出包含吞吐（相对 100 MiB/s 参考输入的倍数）、
哈希校验和峰值临时内存。
