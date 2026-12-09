# fastlex

面向 Python 的高吞吐 C++ JSON 词法分析组件。一次调用扫描整批文档，返回
token 类型、字节范围、Unicode 码点范围和稳定的截断/错误标志。

## 需求对应

| 需求 | 实现与验证 |
| --- | --- |
| Python 调用 C++ 批量接口 | Python 通过 `ctypes` 一次调用 `fastlex_scan_batch_view`，整批输入在 C++ 内扫描；结果采用零拷贝借用视图 |
| 转义与 Unicode | `\uXXXX`、代理对、直接 UTF-8 都产生同一 `STRING` 类型；`value` 解码后等价，`raw`/范围保留源字面量 |
| 截断输入 | token 不丢字节，最后一个不完整 token 的 `end` 精确等于输入长度，并带 `INCOMPLETE`/`UNTERMINATED` 等标志 |
| 相同标记和范围 | 单条 `scan`、批量 `scan_many`、Python `str` 与 UTF-8 `bytes` 结果逐字段一致；测试枚举代表文档的每个字节前缀 |
| ≥ 250 MB/s | 16 MiB 高密度 JSON 的 Python 端到端约 290–390 MB/s；长字符串/Unicode 均超过 750 MB/s |

## Python API

```python
import fastlex

batch = fastlex.scan(br'{"name":"\u4f60\u597d","ok":true}')
for token in batch:
    print(token.kind_name, token.raw, token.byte_range, token.char_range)

# 一次 C++ 调用扫完整批，结果按输入索引对齐
batches = fastlex.scan_many([
    b'{"a":1}',
    br'"\u4f60"',
    b'"unterminated',
])

tokens = batches[1].tokens()       # 按需物化 Python 对象
value = tokens[0].value            # "你"
```

主要接口：

- `scan(value) -> TokenBatch`：单条扫描。
- `scan_many(values) -> list[TokenBatch]`：批量扫描，只跨 C ABI 一次。
- `tokenize(value)` / `tokenize_many(values)`：返回已物化的 `Token` 列表。
- `Lexer(...).scan_many(...)`：复用扫描选项。

`TokenBatch` 是轻量借用视图，保存整批结果并支持 `len`、索引和迭代。
`Token` 对象本身只占用少量 Python 内存；不会在扫描阶段为每个 token 创建
Python 对象。`tokenize`/`tokenize_many` 用于需要完整对象列表的场景，会支付
逐 token 物化成本。

### 范围约定

- `start`/`end`：原始输入中的 UTF-8 字节偏移，半开区间 `[start, end)`。
- `char_start`/`char_end`：按 Unicode 标量计数的半开区间。合法多字节 UTF-8
  计一个码点；非法字节序列按一个替换码点计数。
- 字符串 token 的范围包含两侧引号和全部转义字符。例如 `"\u4f60"` 占
  `0:8` 字节，而直接写 `"你"` 占 `0:5` 字节；两者类型相同、解码值相同，
  范围反映各自的原始源码。
- 所有 token 范围按原始字节流递增，截断不会改变已完成 token 的位置。

### Token 与标志

`TokenKind`：`INVALID`、`WHITESPACE`、`STRING`、`NUMBER`、`TRUE`、`FALSE`、
`NULL`、`OBJECT_START`、`OBJECT_END`、`ARRAY_START`、`ARRAY_END`、`COLON`、
`COMMA`、`EOF`。

`TokenFlag`：

- `INCOMPLETE`：输入在构造 token 的中途结束。
- `UNTERMINATED`：字符串缺少结束引号。
- `INVALID_ESCAPE`：非法转义。
- `INVALID_UNICODE`：非法 `\u` 序列或孤立代理。
- `INVALID_UTF8`：字符串/输入包含非法 UTF-8。
- `INVALID_NUMBER`：非法或截断的数字。
- `CONTROL_CHARACTER`：字符串包含未转义控制字符。
- `INVALID_KEYWORD`：不完整的 `true`/`false`/`null` 词形。

`Token.incomplete`、`Token.valid` 和 `TokenBatch.diagnostics()` 提供聚合查询。
扫描器只做词法分析，不校验对象/数组配对、顶层值数量等语法约束。

## C++ API

```cpp
#include "fastlex/fastlex.h"

fastlex::Options options;
fastlex::ScanResult result;
fastlex::scan(R"({"x":"\u4f60"})", options, result);

std::string_view inputs[] = {a, b, c};
std::vector<fastlex::ScanResult> batches;
fastlex::scan_batch(inputs, 3, options, batches);
```

核心为无共享状态的纯函数路径，可并发调用。单条输入上限为 `UINT32_MAX`
字节，这与 32 位 token 偏移 ABI 一致。

C ABI 位于 `include/fastlex/c_api.h`：

- `fastlex_scan_batch`：把结果复制到调用方读取的连续 token 数组，适合非
  Python 调用方。
- `fastlex_scan_batch_view`：Python 使用的零拷贝变体，token 指针借用
  C++ 结果存储，必须成对调用 `fastlex_free_batch_view`。
- `fastlex_decode_string`：按与扫描器一致的规则解码 JSON 字符串字面量。

## 构建与测试

```bash
make                 # 构建 build/libfastlex.so、测试和基准
make test            # C++ ctest + Python unittest
make bench           # C++ 核心吞吐 + Python 端到端吞吐门禁
python3 -m pip install .
```

Python 首次 `import fastlex` 时若找不到共享库，会自动调用 CMake 构建到
`build-python/`；可通过 `FASTLEX_LIB` 指定已有库，或通过
`FASTLEX_BUILD_DIR` 指定构建目录。
CMake 默认启用 `-march=native`，需要可移植二进制时传
`-DFASTLEX_NATIVE=OFF`。

## 性能

参考机器：Intel Core Ultra 7 265K，g++ 15，`-O3 -march=native`，16 MiB
文档。Python 数字为包含 `ctypes` 调用和按批构造视图的端到端吞吐：

| 负载 | Python `scan_many` | C++ 核心 |
| --- | --- | --- |
| 高密度对象/标量 token | ~290–390 MB/s | ~1.0 GB/s |
| 单条长字符串 | ~1.9–2.3 GB/s | ~2.4 GB/s |
| 直接 UTF-8 + `\u` 转义 | ~0.75–1.05 GB/s | ~1.5 GB/s |
| 64 条混合小文档 | ~1.8–2.8 GB/s | — |

高密度用例按 token 数计约 500 万个 token/16 MiB，是最难达到 250 MB/s 的
负载。`python3 benchmarks/bench_python.py` 在任一项低于 250 MB/s 时以非零
退出码结束。
