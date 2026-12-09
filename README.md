# resp3-stream

零依赖、增量式 RESP3 流解析库（Rust 2021）。它面向单连接字节流，支持任意
分片边界、完整消息交付、精确错误定位和坏帧后重新同步。

## 特性

- 覆盖 RESP3 常用类型：
  - `+` 简单字符串、`-` 错误、`:` 整数、`,` 浮点、`#` 布尔、`(` 大整数。
  - `$` 大块字符串，支持 `$0`、二进制内容、载荷内 `\r\n` 和兼容空 bulk `$-1`。
  - `=` verbatim string，保留 `encoding` 与文本。
  - `_` null。
  - `*` 数组、`%` 映射、`~` 集合、`>` push 消息。
  - `|count` 属性段；属性会绑定到紧随其后的完整标量或容器，并支持嵌套属性。
- 显式容器栈替代递归，默认最大深度 2048，可通过 `Options::max_depth` 调整。
- 头部行使用有界缓冲，默认上限 8 KiB；bulk 载荷按分片写入输出值，解析器自身
  只保留状态和当前载荷目标。
- `Parser::feed` 只在顶层帧完整后产生一个 `Event::Message`；半条消息不会交给
  调用方，已交付消息不会重复。
- 错误携带绝对字节偏移、帧起始偏移和可选恢复点；同一畸形流无论按整包、固定
  分片还是逐字节喂入，错误位置保持一致。
- 默认恢复模式会报告 `Event::Error` 并跳过当前坏帧的可确定边界，随后继续解析
  同一连接上的合法消息。
- 提供 `Connection<R: Read>`，用固定 8 KiB 读缓冲包装阻塞连接。

## 快速使用

在 `Cargo.toml` 中加入本地路径依赖：

```toml
[dependencies]
resp3-stream = { path = "." }
```

```rust
use resp3_stream::{Event, Parser};

let mut parser = Parser::new();
let stream = b"*2\r\n$3\r\nfoo\r\n$3\r\nbar\r\n";

for chunk in stream.chunks(7) {
    let report = parser.feed(chunk);
    for event in report.events {
        match event {
            Event::Message(message) => {
                println!("{}..{}: {:?}", message.start_offset, message.end_offset, message.value.kind);
            }
            Event::Error(error) => eprintln!("{error}"),
        }
    }
}

parser.finish()?;
```

需要一次性严格解析完整字节切片时，可使用：

```rust
let messages = resp3_stream::parse_all(&bytes)?;
```

`parse_all` 遇到第一个畸形帧即返回带偏移的 `ParseError`；流式 `Parser` 则默认
发出错误事件并继续恢复。

## 单连接读取

```rust
use std::net::TcpStream;
use resp3_stream::Connection;

let stream = TcpStream::connect("127.0.0.1:6379")?;
let mut connection = Connection::new(stream);

while let Some(item) = connection.next_result()? {
    match item {
        Ok(message) => handle_message(message),
        Err(error) => eprintln!("bad frame at {}: {error}", error.offset),
    }
}
```

## 分片与交付语义

- 每次 `feed` 可传入任意长度字节，包括 1 字节；CRLF 可能跨两次调用，状态机
  会保留未完成的行或 bulk 计数。
- 数组、映射、集合、push 和属性段都按 RESP 长度/计数驱动，不依赖调用方给出的
  chunk 边界。
- 空数组、空映射、空集合、空 push 和 `|0` 都作为完整帧立即完成。
- 深层嵌套使用显式栈；测试覆盖 1024 层随机分片和 2048 层内存检查。
- 超长 bulk 的载荷可以包含任意字节，包括 `\r\n` 和类型标记；长度由头部精确
  界定。测试覆盖 2,000,003 字节确定性载荷的整包、4 KiB 和逐字节解析。
- 每条消息只在顶层帧闭合时进入事件队列一次；测试用 500 条重复命令和多种
  分片计划核对数量、内容与绝对偏移。

## 错误定位与恢复

`ParseError` 包含：

- `kind`：稳定的错误类别。
- `offset`：触发错误的字节在整条连接中的绝对偏移。
- `frame_start`：当前顶层帧起始偏移。
- `resume_offset`：当坏帧边界可由长度或终止符确定时给出的恢复点。

典型恢复策略：

- 未知 marker、错误整数/布尔/空 null 等头部错误：坏行的 CRLF 已消费，直接从
  下一字节继续。
- bulk 终止符错误：按声明长度定位载荷末尾，跳过名义上的两个终止字节后继续。
- 嵌套子帧错误：丢弃尚未完成的整个顶层容器状态，从坏帧后的字节重新同步；
  不会输出半条容器消息。
- EOF 时仍有未闭合合法帧，`finish()`/连接 EOF 会返回 `Truncated`。

随机字节和变异流测试保证解析器不 panic，并校验所有偏移不越界。

## 验证

一键验收：

```sh
./scripts/check.sh
```

该脚本依次运行：

1. `cargo fmt --all -- --check`
2. `cargo clippy --all-targets -- -D warnings`
3. `cargo test --all-targets`（19 个集成测试，含协议、连接、内存、嵌套属性和模糊测试）
4. `cargo run --release --bin resp3-memcheck`
5. release 吞吐门槛：4 KiB 随机分片、64 MiB 负载，要求不低于 `4 × 100 MiB/s`

单独运行：

```sh
cargo test --all-targets
cargo run --release --bin resp3-memcheck
cargo run --release --bin resp3-bench -- --bytes 67108864 --runs 3 --mode random
cargo run --release --example basic
```

在当前开发机（Intel Core Ultra 7 265K、Ubuntu、Rust 1.100）的一次完整验收中：

- 19 个集成测试全部通过，Clippy 与格式检查无警告。
- 2048 层嵌套且当前组装 16 MiB bulk 时，`Parser::auxiliary_bytes()` 为
  `82,136` 字节（80.21 KiB），低于 128 KiB 解析器额外工作集目标；16 MiB
  属于消息载荷缓冲，不计入解析器辅助状态。
- 4 KiB 随机分片的 64 MiB release 基准最佳吞吐约 `6.3 GiB/s`，远超
  `400 MiB/s` 门槛。
- 逐字节喂入的极端分片路径在 8 MiB 负载下约 `233 MiB/s`；正确性由逐字节
  测试保证，真实连接默认使用 8 KiB 读取缓冲。

## 目录

- `src/lib.rs`：公共导出与 `parse_all`。
- `src/parser.rs`：增量状态机、分块游标、容器栈、错误恢复和基准辅助计数。
- `src/value.rs`：`Value`、`ValueKind`、`Attribute`、`Message`。
- `src/error.rs`：稳定错误类型与绝对位置。
- `src/connection.rs`：`std::io::Read` 单连接适配器。
- `src/bin/bench.rs`：分片吞吐基准与 4 倍输入速率门槛。
- `src/bin/memcheck.rs`：128 KiB 辅助工作集断言。
- `tests/`：RESP3 一致性、连接、内存和确定性模糊测试。
- `examples/basic.rs`：分片流式解析与恢复示例。

`Connection::next_result` 把畸形帧表示为 `Ok(Err(ParseError))`；再次调用会继续
读取后续消息，因此一个坏帧不会终止整条连接。
