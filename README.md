# arcstream

纯 Python 标准库实现的定长包归档流读写库。归档可从**任意字节位置**恢复：
扫描器逐字节寻找同时通过魔数与封套 CRC 校验的包边界，损坏包被记录为事件而不是
中断整个流，因此截断、尾零和跨包文件名都不会破坏后续文件的恢复。

## 设计目标

- 任意分块投喂，解析结果与分块边界无关（含逐字节投喂）。
- 从任意字节偏移开始都能重新同步并恢复后续完整包。
- 截断、非零垃圾、尾零、损坏的封套/负载 CRC 均隔离为损坏事件。
- 清单（含 UTF-8 文件名）本身是字节流，记录与文件名可跨任意包边界切断。
- 清单声明与实际校验结果在 `VerificationReport` 中逐项对齐。
- 峰值内存为 O(单包 + 单块 + 清单元数据)，不随归档总大小增长。

## 包格式

每个包以 17 字节封套开头，定长 65536 字节；最后一个包可为短包：

| 偏移 | 长度 | 字段 |
| --- | --- | --- |
| 0 | 4 | 魔数 `ARC1` |
| 4 | 1 | 包类型（1=数据，2=清单续包，3=收尾头） |
| 5 | 4 | 负载长度 N |
| 9 | 4 | 负载 CRC-32 |
| 13 | 4 | 封套 CRC-32（覆盖前 13 字节） |
| 17 | N | 负载 |
| 17+N | … | 零填充至 65536 字节 |

物理布局为「每个文件的数据包 → 该文件的清单记录包 → 收尾头」。数据先于清单到达，
读取器把未拿到元数据的条目假脱机到临时文件，拿到清单后再以有界分块重放事件，
因此不需要把任何文件完整读进内存。

数据负载为 `u32 条目号 + u32 分片序号（最高位为末片标志）+ 文件字节`；
空文件使用一个零长度末片。清单记录为
`u16 名长 + u8 标志 + u64 大小 + u32 CRC + UTF-8 名称`。

## 快速使用

```python
import io
from arcstream import ArchiveWriter, ArcReader

buffer = io.BytesIO()
with ArchiveWriter(buffer) as writer:
    writer.add_file("hello.txt", b"hello world")
    writer.add_file("empty", b"")

reader = ArcReader()
for event in reader.read(io.BytesIO(buffer.getvalue()), chunk_size=4096):
    ...  # EntryStart / EntryData / EntryEnd
report = reader.finish()
assert report.ok
```

逐步投喂任意字节块：

```python
reader = ArcReader()
for chunk in socket_chunks:
    for event in reader.iter_chunks([chunk]):
        handle(event)
report = reader.finish()
```

直接落盘解压（带路径越界保护）：

```python
report = ArcReader().extract(open("data.arc", "rb"), "/tmp/out")
```

## 恢复与校验语义

- `PacketScanner` 失步后按字节搜索候选魔数，仅当封套 CRC、类型、长度与负载 CRC
  全部通过才确认边界；负载内嵌的 `ARC1` 字节不会造成误同步。
- 纯零跨度（尾零、包填充）计入 `skipped_zero_bytes`，不算硬损坏；非零跨度记录到
  `corrupt_packets`，扫描器在其后继续恢复后续包。
- 数据已完整但清单丢失（如收尾头被截断）的条目通过 `ArcReader.orphans()` 暴露，
  仍可获得条目号、字节数与实际 CRC。
- `finish()` 交叉核对每个条目的存在性、字节数、CRC 以及清单总长度和总包数，
  结果体现在 `ok / missing / size_mismatches / crc_mismatches / truncated`。

## 内存边界

- 写入端只保留一个数据块和一个未填满的清单包；流式生成器无需可 seek。
- 读取端的 RAM 上限为一个包加一个输入块；未匹配清单的条目落在临时文件而非内存。
- `benchmarks/benchmark.py` 通过临时文件流式构建并读取 1 MiB、8 MiB、32 MiB 归档，
  实测峰值 RSS 增量为 0；`tests/test_memory.py` 用 `tracemalloc` 做断言式回归。

## 命令行

```bash
python -m arcstream pack out.arc file1.bin dir/file2.bin
python -m arcstream verify out.arc
python -m arcstream unpack out.arc /tmp/output
```

## 测试

```bash
python -m unittest discover -s tests -v
python benchmarks/benchmark.py
```

测试覆盖逐字节分块往返、任意偏移重同步、尾零与垃圾前缀、中间包损坏隔离、
跨包与多字节 UTF-8 文件名、清单/CRC 不一致报告以及峰值内存边界。
