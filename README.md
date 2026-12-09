# jsonstream-rs

零依赖 Rust 增量 JSON 流解析库。解析器以可恢复状态机逐字节消费输入，
在每个字段、字符串、数字、容器边界完成时立即产出 SAX 风格事件；错误返回
统一的 `Error { kind, offset }`，偏移为跨所有 `feed` 的绝对字节偏移。

## 验收对应关系

- **逐段发布**：`feed()` / `feed_into()` 返回当前块新完成的事件，不要求
  先拿到完整 JSON；`finish()` 冲刷尾部数字并校验 EOF 边界。
- **切分无关**：单字节、固定小块、3 字节、4 KiB、确定性随机块和
  1 字节/大块突发模式得到相同事件序列与错误。`tests/truncation.rs`
  枚举代表性文档的全部前缀和截断输入的全部二路切分点。
- **半字符串/半数字/截断 EOF**：跨块保留未完成 token、UTF-8 前缀、
  转义、`\uXXXX` 与代理对、数字 DFA；`finish_into()` 会先发布已完整的
  尾部数字/字段事件，再返回 `UnexpectedEof` 或 `InvalidNumber`。
- **严格 JSON**：拒绝前导零、非法指数/小数、控制字符、非法 UTF-8、
  非法转义、孤立代理、尾随数据、超深嵌套和超长 token。
- **吞吐**：`tests/throughput.rs` 在 release 下断言所有分块模式的最佳
  吞吐不低于同机整块模式的 80%。
- **内存稳定**：解析器只缓存至多一个未完成 token、容器栈和调用方事件
  缓冲；没有按已处理文档数或流长度累积的历史。`tests/memory.rs` 做
  256 MiB 以上重复流 RSS 断言，`examples/soak.rs` 支持六小时浸泡。

默认接受拼接的多个顶层 JSON 值（JSON Lines 风格），也可用
`Options { allow_multiple_top_level: false, .. }` 收窄为单个文档。
空输入和纯空白输入按空事件流处理；这是显式支持的行为，不是解析成功
一个 JSON 文档。

## 快速使用

```rust
use jsonstream::{Event, Parser};

let mut parser = Parser::new();
let first = parser.feed(b"{\"name\": \"stream\", \"scores\": [1, 2")?;
assert!(first.contains(&Event::Key("name".to_owned())));
assert!(first.contains(&Event::Number("1".to_owned())));

let second = parser.feed(b", 3]}")?;
assert_eq!(
    second,
    vec![
        Event::Number("2".to_owned()),
        Event::Number("3".to_owned()),
        Event::EndArray,
        Event::EndObject,
    ]
);
parser.finish()?;

// 截断时也可保留错误前已经发布的事件。
let mut events = Vec::new();
parser.feed_into(b"{\"a\": 12", &mut events)?;
let error = parser.finish_into(&mut events).unwrap_err();
assert_eq!(error.offset, 7);
```

数字事件保留原始文本（如 `1e-324`、超长整数），不提前转成浮点而损失
精度；`Key` 和 `Str` 是已解码的 Rust `String`。

## API

- `Parser::new()` / `Parser::with_options(Options)`：创建解析器。
- `feed(&[u8]) -> Result<Vec<Event>, Error>`：喂入一块并取回事件。
- `feed_into(&[u8], &mut Vec<Event>) -> Result<(), Error>`：复用事件缓冲。
- `finish() -> Result<Vec<Event>, Error>`：结束输入并返回尾部事件。
- `finish_into(&mut Vec<Event>) -> Result<(), Error>`：把尾部事件写入
  调用方缓冲；即使随后返回 EOF 错误，已发布事件仍保留。
- `reset()`：出错或复用解析器时清空状态并保留已分配容量。
- `Options`：`max_depth`（默认 512）、`max_token`（默认 64 MiB）、
  `allow_multiple_top_level`（默认 `true`）。

## 验证

```sh
scripts/check.sh
cargo test
cargo test --release --test conformance --test errors --test truncation --test fuzz
cargo test --release --test throughput -- --ignored --nocapture
cargo test --release --test memory -- --ignored --nocapture
cargo run --release --example bench -- 32
cargo run --release --example soak -- 21600 4096
```

`scripts/check.sh` 依次执行格式化检查、严格 Clippy、debug 全量测试、
release 一致性/错误/截断测试、80% 吞吐断言和 RSS 稳定断言。六小时浸泡
预热后每 5 秒采样 `/proc/self/status` 的 `VmRSS`，相对基线增长超过
8 MiB 即以非零码退出。

最终运行 `scripts/check.sh` 时，20 个非忽略测试在 debug 与 release 下
均通过，严格 Clippy 无警告；吞吐测试记录为整块 `103.3 MB/s`，单字节
`96.4 MB/s`（93.3%），随机块 `127.3 MB/s`（123.2%），所有分块模式都
高于 80% 门槛。内存测试基线/峰值均为 `4.1 MiB`、增长 `0 KiB`。
另外实际运行 `cargo run --release --example soak -- 120 4096`：120 秒内
循环喂入约 `23.7 GB`，RSS 全程 `2.4 MiB`、预热后最大增长 `0 KiB`、
退出码 `0`。这些数值受同机并行任务和调度影响，正式门槛以测试中的 80%
断言和 `soak -- 21600` 六小时命令为准。

## 目录

- `src/lib.rs`：事件、错误、Options 与增量状态机。
- `tests/common/`：确定性 RNG、JSON 生成器、切分助手和独立参考解析器。
- `tests/conformance.rs`：固定语料、随机文档、全二路切分和增量发布。
- `tests/errors.rs`：错误种类、绝对偏移、跨切分一致性和资源限制。
- `tests/truncation.rs`：全前缀、全截断切分和错误前字段事件。
- `tests/fuzz.rs`：3500 个随机字节与结构化变异的切分差分。
- `tests/throughput.rs` / `tests/memory.rs`：性能与 RSS 门槛。
- `examples/bench.rs` / `examples/soak.rs`：基准表和长时内存浸泡。
