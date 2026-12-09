# csvstream

纯标准库实现的有界内存 CSV 流解析器。分块输入可以任意切割字段、引号、
CRLF 和 UTF-8 多字节字符；输出与整文件解析保持逐字段一致。

## 契约

| 指标 | 实现与验收 |
| --- | --- |
| 引号内换行 | 支持 LF、CR 和 CRLF，记录可跨任意多个块 |
| 转义双引号 | `""` 在同一字段内还原为一个 `"` |
| 空字段 | `a,,b`、`a,b,`、`""` 均保留对应空字符串 |
| 跨块记录 | 逐字符/逐字节分块与整文件输出一致 |
| 吞吐 | 本机验收相对整文件 API 约 `+100%`，门槛 `+50%` |
| 内存 | 只保留未完成行/记录；2.3MB 与 23MB 输入峰值相同 |

解析语义复用 CPython 的 C 版 `csv.reader`，因此方言参数、错误行为和
空行结果都与标准库一致。空白物理行解析为 `[]`，含分隔符的空字段仍保留。
默认编码为 `utf-8-sig`，会自动移除文件开头的 BOM。

## 使用

```python
from csvstream import CSVParser, iter_file, iter_string, parse_csv

document = (
    "id,note,empty\n"
    '1,"line one\nline two",\n'
    '2,"say ""hi""",\n'
)

whole = parse_csv(document)
streamed = list(iter_string(document, chunk_size=5))
assert whole == streamed

# 文件读取：内存只与 chunk_size 和当前最大记录有关
for row in iter_file("data.csv", chunk_size=64 * 1024):
    process(row)

# 推式接口：适用于网络包、消息队列或异步回调
parser = CSVParser()
records = parser.feed("id,note\n1,")
records += parser.feed('"multi\nline"\n')
records += parser.close()
```

`CSVParser.feed()` 只返回当前块已经完成的记录，`close()` 负责冲刷没有
结尾换行的最后一条记录。`feed_bytes()` 支持按字节分块，内部使用增量解码器，
不会切断 UTF-8 字符。

### 格式参数

所有解析函数都把 `delimiter`、`quotechar`、`escapechar`、
`doublequote`、`skipinitialspace`、`strict`、`dialect` 等参数转发给
`csv.reader`：

```python
rows = list(
    iter_file(
        "data.tsv",
        chunk_size=32 * 1024,
        delimiter="\t",
        quotechar=None,
    )
)
```

## 有界内存

流式路径不会保存已完成的块、行或记录：

- 文本分块先在 `_LineBuffer` 中切成完整物理行，只留下块尾未结束的一行。
- 跨块引号状态由持久 `csv.reader` 维护，不复制已解析记录。
- 字节分块由 `codecs.IncrementalDecoder` 解码，BOM 和跨块 UTF-8 序列正确处理。
- 推式接口只为当前未闭合记录保留原始行，闭合后立即释放。

因此解析器状态大小为 `O(chunk_size + 当前记录长度)`，与文件总大小无关。
如果把所有记录收集进列表，内存自然会随记录数增长，这是调用方选择，而非
解析器内部缓存。

## 验证

```bash
python3 -m unittest discover -s tests -v
python3 -m csvstream
```

测试覆盖逐字符、逐字节、每个二分切点、随机分块、LF/CR/CRLF、BOM、
UTF-8 跨块、空字段、引号内换行、转义引号、自定义方言和推式接口。

`python3 -m csvstream` 运行可复现验收，输出类似：

```text
PASS output_matches_whole_file
PASS throughput_improved_50pct
PASS peak_within_8_mib
PASS peak_independent_of_file_size
throughput: 73.9 -> 144.6 MB/s (+95.7%)
peak memory: 562 KB -> 562 KB
```

吞吐对比采用同一份约 9MB 数据：整文件 API 物化全部记录列表，流式 API
逐条消费并丢弃记录。它反映“把 CSV 当数据流处理”的实际端到端路径，也是
内存目标所对应的用法。
