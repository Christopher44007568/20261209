# cmstream

零第三方依赖的 Python 3.10+ CommonMark 流式解析与事件输出库。解析器面向
单文档输入，按 UTF-8 字节任意分块消费；同一文档整块、固定小块、逐字节和
随机大小分块输入会产生相同的最终 AST、规范化 JSON 哈希与事件哈希。

实现范围包括代码围栏、常用内联标记、链接引用定义、长段落和任意嵌套列表；
它不依赖 `markdown-it-py`、`mistune` 或其他 Markdown 解析器。

## 验收契约

| 指标 | 实现 |
| --- | --- |
| 分块无关 | 逐字节、2/3/5/7/31 字节、随机块、CR/LF/CRLF 和全部二路切点均得到相同 AST 与哈希 |
| 代码围栏 | 反引号/波浪线、长度匹配的闭合围栏、info string、列表内围栏；围栏内容不进入内联解析 |
| 内联标记 | `*`/`_` 强调与加粗、反引号代码段、行内链接、引用链接、图片、autolink、转义、实体、硬/软换行 |
| 引用定义 | full/collapsed/shortcut 形式；标签大小写与空白规范化；重复定义保留第一个；前向引用在 EOF 前统一求解 |
| 长段落 | 不含潜在内联结构的普通行立即输出；仅保留当前待判定行，峰值内存不随段落长度增长 |
| 嵌套列表 | 项目符号、有序列表、同级/嵌套项目、空行后的兄弟项目、列表内围栏 |
| 稳定错误 | `ParseError` 携带全局绝对字节 `offset`、1-based `line/column` 和机器可读 `code`；偏移永远位于 `[0, 输入字节数]` |
| 吞吐 | 验收语料上流式事件消费为整块 AST + 规范化哈希路径的 `>= 1.4x` |
| 额外内存 | 流式文件路径的解析器峰值分配不超过输入字节量的 8% |
| 首内容事件 | 不含前向引用的文档，首个块级事件在 128 KiB 输入前产生 |

## 快速使用

```python
from cmstream import MarkdownParser, parse_document, iter_events

text = """\
# Title

Text with *emphasis*, **strong**, `code`, and [a link][id].

[id]: /target "title"

- outer
  - inner

```python
print("literal")
```
"""

document = parse_document(text)
print(document.digest())
print(document.canonical_json())

parser = MarkdownParser()
events = parser.feed("Text with *em")
events += parser.feed("phasis* [x][ref]")
events += parser.feed("\n\n[ref]: /url")
events += parser.finish()
```

文件流不需要把文件内容载入内存：

```python
from cmstream import iter_file_events

for event in iter_file_events("large.md", chunk_size=64 * 1024):
    consume(event)
```

`iter_events(source, chunk_size=...)` 和 `iter_file_events()` 会把内部分块
上限限制为 4 KiB。事件密集型 Markdown 在 64 KiB 批次中可能产生上千个
`Event` 对象，足以破坏 8% 额外内存目标；4 KiB 批次同时缩短首个事件延迟。
需要自行控制批次和背压时使用 `feed_into(data, sink)`，事件在解析过程中
直接写入 sink。

## API

- `MarkdownParser(options=None, build_ast=True)`
  - `feed(str|bytes) -> list[Event]`
  - `feed_into(str|bytes, emit)`：零事件列表的中途回调接口
  - `finish() -> list[Event]` / `close()`
  - `finish_into(emit)`
  - `document -> Document`（仅完成且 `build_ast=True` 时可用）
- `parse_document(source, options=None, chunk_size=None) -> Document`
- `parse_events(source, options=None, chunk_size=None) -> list[Event]`
- `iter_events(source, options=None, chunk_size=64*1024) -> Iterator[Event]`
- `iter_file_events(path, options=None, chunk_size=64*1024) -> Iterator[Event]`
- `ParserOptions(max_depth=128, strict=False, max_line_bytes=16 MiB)`

`feed()` 只返回本次调用新完成的事件。空块如果在当前调用中还没有可确定的
内容，不会伪造事件；`finish()` 负责冲刷最终行、闭合围栏、结束段落和容器，
然后发布 `document_end`。

### 事件

`Event` 是不可变记录，`to_dict()` 给出稳定字典：

```text
document_start / document_end
block_start / block_end       type = paragraph, heading, code_block, list, list_item
inline_start / inline_end     type = em, strong, link, image
text                          value
softbreak / hardbreak
inline                        type = code_inline, html_inline; attrs.value
reference_definition          label, destination, title, accepted
diagnostic                    code, message, offset, line, column, fatal
```

事件中的 `offset` 是原输入 UTF-8 字节偏移。内联文本事件允许因实现细节合并
成不同长度的片段；`coalesce_events()` 会合并相邻文本，因此
`event_digest()` 与分块方式无关。块级 AST 与事件始终只使用这一套语义。

### AST

`Document.to_dict()` 的形状是：

```json
{
  "type": "document",
  "children": [
    {
      "type": "paragraph",
      "children": [
        {"type": "text", "attrs": {"value": "hello "}},
        {"type": "em", "children": [{"type": "text", "attrs": {"value": "world"}}]}
      ]
    }
  ],
  "references": {"id": {"destination": "/url", "title": "title"}},
  "diagnostics": []
}
```

文本节点的 `attrs.value` 在规范化 JSON 中保持原文；相邻文本节点在
`to_dict()` 中自动合并。`Document.canonical_json()` 使用排序键、无多余空白
和非 ASCII 直出；`Document.digest()` 对其做 SHA-256。

## 前向引用与延迟发布

内联解析时如果出现当前尚未定义的 full/collapsed/shortcut 引用标签，该标签
会进入 unresolved 集合。解析器立即发布已经安全的块开始事件，但不会先发布
它的子事件；后续事件进入同一队列。文档结束时使用最终引用命名空间解析这些
占位块，再按原顺序冲刷队列。因此：

- 前向引用可以被解析，不会先按“未定义文字”发布一次、随后再改成链接；
- 已经解析完成的块不会因为后续引用定义而重写；
- 未定义标签在 EOF 时统一保持字面文本；
- 事件不丢失、不重复，AST 也只有最终一份。

这允许前向引用文档的事件延迟到 `finish()`，符合“可延后发布”的约束；不含
前向引用的普通文档不会进入该队列。

## 有界内存

流式路径 `build_ast=False` 不保留已关闭块：

- 字节输入只在 `_pending` 中保留当前未结束的物理行；
- 普通段落行在安全时立即输出，只保留下一行用于判断是否真的存在换行；
- 含内联敏感字符的未完成段落才需要保留从该处起的原文；
- 前向引用占位块需要保留原文直到 EOF，这是为保持单一语义而支付的显式代价；
- 已消费块、已输出事件和已关闭列表不会累积。

因此，全文字段落、分块文件、代码围栏和普通嵌套列表的内存与文档总长度基本
无关。前向引用文档的峰值与未解析区间的长度成正比。

## 错误与诊断

默认 `strict=False`：可恢复问题写入 `Document.diagnostics` 并发布
`diagnostic` 事件，文档继续解析。`strict=True` 时同一个位置抛出
`ParseError`。下列错误位置在所有分块方式下完全一致：

- `invalid_utf8`：非法 UTF-8 字节；
- `unclosed_fence`：EOF 前仍未闭合的代码围栏，位置指向开围栏行；
- `malformed_reference_definition`：引用定义缺少合法目标或标题未闭合；
- `max_depth_exceeded`：列表或内联嵌套超过 `max_depth`；
- `line_too_long`：物理行超过 `max_line_bytes`。

错误对象不会指向输入末尾之外。`strict=False` 下未闭合围栏仍按 CommonMark
扩展到 EOF，并在 AST 中形成完整的 `code_block`。

## 验证

```bash
python3 -m unittest discover -s tests -v
python3 -m cmstream
```

测试包含固定语料、逐字节/固定小块、每个二路切点、40 组随机切分、CRLF/CR、
围栏长度、引用前向/重复/未定义、列表层级、字节错误位置边界与事件/AST
双路径一致性。

当前机器上的最后一次验收输出：

```text
corpus: 2.99 MB
PASS chunk_invariant_ast_and_events
PASS first_content_event_latency: 4096 bytes
PASS throughput_1_4x: stream 3.0 MB/s, whole+hash 1.3 MB/s, ratio 2.37x
PASS peak_extra_memory_8pct: input 8.0 MB, peak 253 KiB, ratio 3.23%
```

吞吐基线是同一语料的“整块 `parse_document` + 规范化 JSON + SHA-256”路径；
流式侧为 `iter_events` 逐事件消费，不构建 AST、不保留事件列表。正确性检查
在测速与测内存之前执行，任何哈希不一致都会让验收直接失败。

## 目录

- `cmstream/parser.py`：字节分块前端、块级状态机、列表/围栏/引用定义；
- `cmstream/inline.py`：内联扫描、分隔符配对、链接与引用解析；
- `cmstream/model.py`：事件、AST、规范化哈希和错误记录；
- `cmstream/acceptance.py`：可复现的正确性、吞吐、延迟和内存验收；
- `tests/`：分块一致性、功能与错误位置测试。

本实现是面向上述契约的 CommonMark profile；未额外承诺 CommonMark 规范中的
blockquote、setext heading、缩进代码块和 HTML block 等本任务未要求的块类型。
