# yaml-stream

面向多文档 YAML 流的稳定解析库。仓库是一个 Cargo workspace：

- `yaml-stream-core`：文档边界扫描、并行批次调度、绝对错误位置。
- `yaml-stream`：对外 API、`DocumentStream`、读取器适配与基准程序。

底层使用 `saphyr` 的 YAML 1.2 实现。对象模型为 `saphyr::YamlOwned`，
mapping 保持源码插入顺序，别名会解析为内容，重复键按 YAML 规范报错。

## 保证

- `---` 与 `...` 按顶层文档语义处理；显式空文档也会成为一条记录。
- 锚点和别名只在当前文档有效；跨文档引用会产生带绝对位置的错误。
- 错误位置统一为 1-based 行列，同时保留 0-based Unicode 字符索引。
  并行的 1 MB 批次会把位置精确换算回原始流。
- 单流最多同时构建 `MAX_ACTIVE_DOCUMENTS = 4` 个活跃文档。
- 批次结果按原始文档顺序合并；先出现的错误优先返回。
- 对同一输入重复解析，文档顺序、内容和跨度保持稳定。

## 使用

```rust
use yaml_stream::parse_str;

let docs = parse_str("name: first\n---\nname: second\n").unwrap();
assert_eq!(docs.len(), 2);
assert_eq!(
    docs[1].root.as_mapping_get("name").unwrap().as_str(),
    Some("second")
);
```

读取器版本：

```rust
use std::io::Cursor;
use yaml_stream::parse_reader;

let docs = parse_reader(Cursor::new("a: 1\n---\nb: 2\n")).unwrap();
assert_eq!(docs.len(), 2);
```

迭代器版本：

```rust
use yaml_stream::DocumentStream;

let stream = DocumentStream::parse("a: 1\n---\nb: 2\n").unwrap();
for document in stream {
    assert!(document.index < 2);
}
```

带统计信息的解析：

```rust
use yaml_stream::parse_str_with_stats;

let (docs, stats) = parse_str_with_stats("---\na: 1\n---\nb: 2\n").unwrap();
assert!(stats.max_active_documents <= yaml_stream::MAX_ACTIVE_DOCUMENTS);
```

## 错误

```rust
use yaml_stream::parse_str;

let error = parse_str("---\na: 1\n---\nroot:\n  child: 1\n   bad: 2\n")
    .unwrap_err();
assert_eq!(error.document(), 1);
assert_eq!(error.location().line, 6);
```

`StreamError` 的 `Display` 形式为：

```text
document 1 at 6:14: while parsing a block mapping, did not find expected key
```

## 并发与状态上界

无指令的流会先按顶层 `---` 切分文档，再把连续文档聚成约 1 MB 的批次。
批次通过固定 4 线程池执行，因此同时存在的文档构建状态不超过 4 个。
包含 `%YAML` 或 `%TAG` 指令的流走单状态顺序路径，以保留指令作用域语义。

`ParseStats::max_active_documents` 是运行期高水位，可直接用于断言：

```rust
assert!(stats.max_active_documents <= yaml_stream::MAX_ACTIVE_DOCUMENTS);
```

## 性能

基准包含两档负载，分别反映扫描/复制密集型与对象分配密集型工作：

```bash
cargo run --release --bin yaml-stream-bench
```

本机（Intel Core Ultra 7 265K，4 个工作线程）实测：

```text
bulk-scalar:   15904 docs, 64 MB, max active 4, ~1173 MB/s
small-records: 268519 docs, 16 MB, max active 4, ~84 MB/s
```

4 KB 块标量流的单流吞吐超过 100 MB/s。极小记录流的瓶颈是每文档大量
节点和映射分配，而不是扫描；其状态上界仍为 4，吞吐随分配器与缓存状态
存在波动。不要用极小对象数量下的结果代表大载荷吞吐。

## 验证

```bash
cargo test --workspace
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
```

语义测试覆盖：隐式/显式文档边界、`...`、空文档、读取器、指令回退、
锚点复用、跨文档引用、重复键、缩进错误、块标量中的伪分隔符、
多行 flow 集合、Unicode 列位置、批次顺序以及并发状态上界。
