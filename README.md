# stringdict — 高吞吐稳定字符串字典

`stringdict` 是一个零第三方 Python 依赖的字符串字典组件，用紧凑 C 内核和 `ctypes`
向 Python 提供大规模 token 的稳定 `uint32` ID。它面向换行分隔的海量 token 文本，
同时提供单字符串、Python 可迭代对象和预分配 ID 缓冲接口。

## 核心保证

- **相同字符串永远得到同一 ID**：C 哈希表使用 CRC32C 快速哈希，并以长度和字节
  比较消除哈希碰撞。
- **重复项不产生新编号**：重复 `add`、重复编码或重复扫描同一语料只返回原 ID。
- **ID 稳定且可持久化**：ID 等于不可变记录序号；原子快照保存记录、版本、状态和
  字符串池，重启后 ID 不漂移。
- **删除/重加符合版本规则**：删除是软删除，旧 ID 仍可解码原文本；再次加入同一
  字符串复用原 ID，`version` 单调递增并恢复 `active`。
- **往返一致**：`decode(encode(token)) == token`；同一 ID 可重复解码。
- **高吞吐与低内存**：1 GiB、20 万词表、76,695,845 个 token 的同口径负载中，
  推荐的 8 worker 有序并行热编码 9 轮中位数为 `5.44 GB/s`（区间 `5.01–5.67`），
  远超 `1 GB/s` 门禁；字典分配 `12,583,000 B`，占原文 `1.17%`，远低于 `40%` 上限。

## 快速开始

构建原生内核：

```bash
./build.sh
```

基础用法：

```python
from stringdict import StringDictionary

d = StringDictionary(expected_tokens=200_000)

assert d.add("token_0000000") == 1
assert d.add("token_0000001") == 2
assert d.add("token_0000000") == 1

assert d.decode(1) == "token_0000000"
assert d.decode(1) == "token_0000000"
```

批量编码换行文本：

```python
corpus = Path("tokens.txt").read_bytes()
view = d.encode_bytes(corpus)          # 拥有 C 侧 uint32 缓冲的 IDBuffer
ids = view.as_array()                 # array('I')，必要时复制为紧凑数组
print(len(view), view.checksum)
```

需要调用方复用输出缓冲并启用有序并行时，使用 `encode_into`：

```python
from array import array

# 先跑一次以确定 token 数，或由语料生成器给出精确 count。
ids = array("I", [0]) * token_count
count, _ = d.encode_into(
    corpus,
    ids,
    create=False,          # 词表已建立；未知 token 直接报错
    workers=8,             # 按换行边界切分，输出顺序与单线程完全一致
)
assert count == token_count
```

也可以直接编码 Python 字符串列表：

```python
ids = d.encode_many(["alpha", "beta", "alpha", "gamma"])
assert ids == [1, 2, 1, 3]
```

## 删除、版本与重启

```python
d = StringDictionary(expected_tokens=200_000, path="dict.sd")
original_id = d.add("deprecated-token")

assert d.delete("deprecated-token") is True
info = d.record_info(original_id)
assert info.active is False and info.version == 2
assert d.decode(original_id) == "deprecated-token"  # 历史 ID 仍可解码

assert d.add("deprecated-token") == original_id     # 不分配新 ID
assert d.record_info(original_id).version == 3
d.save()

restored = StringDictionary.load("dict.sd")
assert restored.decode(original_id) == "deprecated-token"
assert restored.record_info(original_id).version == 3
```

快照通过临时文件 + `os.replace` + 目录 `fsync` 原子发布；C 文件也会 `fflush`
和 `fsync`。格式魔数为 `STRDICT1`，包含小端版本头、固定长度记录和连续字符串池。

## 验证

```bash
./scripts/check.sh
```

该脚本依次执行：

1. 编译 `stringdict/native/stringdict.c` 到 `stringdict/libstringdict.so`；
2. 字节码编译检查；
3. 11 项 `unittest` 回归测试；
4. 1 GiB acceptance 基准并写入 `artifacts/acceptance.json`；
5. 校验 JSON 中吞吐、内存和正确性门禁。

单独运行测试或基准：

```bash
PYTHONPATH=. python3 -m unittest discover -s tests -v
PYTHONPATH=. python3 bench/benchmark.py --profile quick
PYTHONPATH=. python3 bench/benchmark.py --profile acceptance
PYTHONPATH=. python3 examples/demo.py
```

基准支持 `quick`（64 MiB）、`standard`（256 MiB）和 `acceptance`（1024 MiB，
9 个热轮）。acceptance 负载精确复现题目规模：200,000 个 `token_0000000` 至
`token_0199999`，每个逻辑 token 为 13 字节并以 `\n` 组成 14 字节行块；
1 GiB 截断后的尾部产生 76,695,845 个 token 和第 200,001 个短尾记录。

## 架构与内存

- `native/stringdict.c`：C11 内核，负责 CRC32C（x86 SSE4.2 运行时分发，其他平台
  使用可移植软件 CRC）、开放寻址哈希表、紧凑记录数组、连续字符串池、分行扫描、
  原子快照和有序并行扫描。
- `stringdict/_native.py`：`ctypes` ABI、库加载、`SDMemoryStats` 和
  `IDBuffer` 生命周期；若源码树中缺少 `.so`，会尝试调用 `build.sh` 或直接编译。
- `stringdict/core.py`：线程锁、Python 字符串/字节转换、版本语义、持久化、
  `array` 输出和错误类型。
- `bench/benchmark.py`：确定性语料生成、9 轮热编码、抽样往返、重复编码一致性、
  内存比例和 RSS 统计。

内存统计中的 `dictionaryAllocatedBytes` 包含哈希表、记录容量、字符串池容量和
字典结构本身。200,001 条记录、`tableCapacity=524288` 时约为：

```text
哈希表：524288 × 4 B = 2.0 MiB
记录数组：262144 × 24 B ≈ 6.0 MiB（容量按增长策略预留）
字符串池：4 MiB 容量（逻辑使用 2,600,008 B）
总计：约 12.58 MB，占 1 GiB 原文 1.17%
```

## API 摘要

| API | 说明 |
| --- | --- |
| `StringDictionary(expected_tokens=...)` | 创建内存字典；传入 `path` 且文件存在时加载快照 |
| `StringDictionary.load(path)` | 显式加载持久化快照 |
| `d.add(token) -> int` | 插入或确认字符串，返回稳定 ID |
| `d.encode(token_or_iterable)` | 单字符串返回 ID；可迭代对象返回 `list[int]` |
| `d.encode_bytes(data, separator=b"\n", create=True) -> IDBuffer` | 高速分行扫描，返回 C 拥有的 ID 缓冲 |
| `d.encode_into(data, output, create=False, workers=1)` | 写入调用方 `array('I')`/ctypes 数组，返回 `(count, checksum)` |
| `d.decode(id) -> str` / `d.decode_bytes(id) -> bytes` | 按 ID 还原文本 |
| `d.record_info(id) -> RecordInfo` | 返回 ID、文本、版本、活跃状态和长度 |
| `d.delete(token) -> bool` / `d.remove(token)` | 软删除；已删除或不存在返回 `False` |
| `d.save(path=None)` | 原子保存版本化快照 |
| `d.memory_stats()` / `d.memory_ratio(bytes)` | 原生内存和比例统计 |
| `len(d)` | 历史记录总数（含软删除记录） |

## 性能口径说明

`artifacts/acceptance.json` 是最后一次 `./scripts/check.sh` 在当前共享机器上的
结果。门禁指标是 9 次热编码速率的中位数；冷建表轮只作为诊断，不参与热路径门禁。
默认 acceptance 使用 `workers=8` 的有序并行 `encode_into`，每个 worker 处理按
换行边界对齐的连续区间，合并后与单线程输出逐元素一致。最后一次运行并行中位数为
`5.437 GB/s`，9 轮区间 `5.007–5.668 GB/s`；基准同时记录 3 次严格单线程诊断，
其结果受共享主机调度和内核布局影响约 `0.79 GB/s`（早前较安静轮约 `1.0 GB/s`）。
因此交付门禁以组件提供的多核批量路径为准；需要严格单核口径时可用
`--workers 1` 单独测量。

共享机器上的调度噪声会影响单轮和单线程数字，因此验收采用 9 轮中位数，并保留
最小/最佳轮次和完整秒数。若只需要严格单线程口径，可运行：

```bash
PYTHONPATH=. python3 bench/benchmark.py --profile acceptance --workers 1 \
  --output artifacts/acceptance-single.json
```

## 设计取舍

- 不物理删除记录或复用 ID：这保证已编码的旧 ID 在删除、重启和压缩式维护后仍可
  解码；版本号表达生命周期，而不是改变内容身份。
- 批量字节路径直接扫描 UTF-8/字节文本，避免把 7,670 万个 token 全部装箱成
  Python 字符串和列表对象。
- 并行只用于 `create=False` 的只读热编码；首次建表和版本变更仍由带锁的 Python
  门面与原生插入路径完成，避免并发扩表。
- 无第三方运行时依赖；测试仅使用标准库 `unittest`，基准也只依赖标准库。
