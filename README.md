# NDJSON 流式读取器

纯 Python 标准库实现的 NDJSON（JSON Lines）流式读取器。只保留当前未完成的一行，已完成记录立即产出，内存不随历史记录数量增长。

## 特性

- 支持任意长度的单行，不设默认行长度上限。
- 支持 UTF-8 多字节字符被任意输入块边界切开。
- 支持末尾没有换行符的最后一条记录。
- 保证记录按输入顺序产出。
- 错误位置不受分块方式影响：提供 1-based 行号、记录号、列号及 0-based 绝对字节偏移。
- 严格校验 UTF-8 与 JSON，拒绝 `NaN`、`Infinity`、`-Infinity`。
- 支持 LF、CRLF、首行 UTF-8 BOM、可选的空行跳过和原始文本行模式。
- 峰值内存为 O(最大单行 + 当前输入块)，而不是 O(历史记录数)。

## 快速使用

### 从二进制流读取

```python
from ndjson_reader import NDJSONReader

with open("events.ndjson", "rb") as source:
    for record in NDJSONReader().read(source, chunk_size=64 * 1024):
        print(record)
```

`read()` 惰性产出记录，适合处理百万级或更大的数据流。

### 逐步投喂数据块

```python
reader = NDJSONReader()

for record in reader.iter_chunks(chunks):
    handle(record)
```

同步场景也可以使用：

```python
reader = NDJSONReader()
records = reader.feed(chunk)   # 完成当前块中可解析的全部记录
records += reader.finish()     # 冲刷末尾无换行符的记录
```

`iter_feed()` 是 `feed()` 的惰性版本。若使用惰性接口，应完整迭代生成器后再投喂下一块。

### 可配置项

```python
NDJSONReader(
    parse_json=True,           # False 时只做 UTF-8 解码并返回 str
    skip_blank_lines=False,    # True 时跳过空行/纯空白行
    max_line_bytes=None,       # 可设置单行字节上限；默认无限
    allow_bom=True,            # 允许首行 UTF-8 BOM
)
```

## 错误定位

所有数据错误均继承 `NDJSONError`，包含以下稳定字段：

- `line_number`：1-based 物理行号。
- `record_number`：1-based 记录序号；失败时表示预期产出的下一条记录。
- `byte_offset`：0-based，相对整个输入流的绝对字节偏移。
- `column`：1-based Unicode 字符列号；UTF-8 错误列由合法前缀字符数计算。

```python
from ndjson_reader import NDJSONError

try:
    list(NDJSONReader().iter_chunks(chunks))
except NDJSONError as exc:
    print(exc.line_number, exc.record_number, exc.byte_offset, exc.column)
```

错误类型：

- `NDJSONDecodeError`：非法或不完整 UTF-8。
- `NDJSONParseError`：合法 UTF-8 但不是合法 JSON。
- `NDJSONLineTooLongError`：超过 `max_line_bytes`。
- `NDJSONStateError`：错误后继续读取或结束后再次投喂。

## 测试与基准

```bash
python3 -m unittest discover -v
python3 benchmarks/benchmark.py --records 1000000
```

在当前 Python 3.14 环境中，100 万条含中文和多字节 emoji 的记录约 8.1 秒处理完成（含 `tracemalloc`），约 743 万条/分钟，明显高于每分钟 100 万条的要求。100 万与 200 万记录对比时，峰值内存分别约 3.39 MiB 和 3.44 MiB，未随历史累计。
