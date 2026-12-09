# TLS 记录与握手消息流解析组件

零依赖 C11 流式解析器，面向单连接的 TLS record/handshake 字节流。解析器本身
不做密码学处理，只负责在任意分块边界下确定性地还原记录与握手消息边界、扩展
字段、告警顺序，并对畸形输入做受控的错误上报与状态恢复。

## 目录

- `include/tls_stream_parser.h`：公共 API 与预算常量
- `src/tls_stream_parser.c`：字节级状态机实现
- `tests/test_parser.c`：语义与边界单测（含分块等价性）
- `tests/fuzz_diff.c`：整块/逐字节/随机分块差分 fuzz
- `tests/bench.c`：吞吐、3.5 倍速率比、万连接内存基准
- `Makefile`：构建、测试、fuzz、基准入口

## 构建与运行

```sh
make test     # 单元测试
make fuzz     # 差分 fuzz（默认 2000 条流，可传参 ./build/fuzz_diff 20000）
make bench    # 吞吐 / 速率比 / 内存基准
make          # 产出 build/libtlsparser.a
```

Sanitizer 校验：

```sh
gcc -std=c11 -g -O1 -fsanitize=address,undefined,leak \
    -Iinclude tests/test_parser.c src/tls_stream_parser.c -o /tmp/t && /tmp/t
```

## 集成方式

调用方提供一块 `sizeof(struct tls_parser)` 存储（可通过 `tls_parser_size()`
获取，便于不透明分配），注册事件回调后，把网络读到的任意长度缓冲区反复送入
`tls_parser_feed`，连接结束时调用 `tls_parser_finish`。事件内存只在回调期间
有效，需要保留请自行拷贝。

```c
tls_parser *p = malloc(tls_parser_size());
tls_parser_init(p, on_event, my_ctx);
tls_parser_feed(p, chunk, chunk_len);   /* 可重复、任意分块 */
int rc = tls_parser_finish(p);          /* 区分正常关闭与异常关闭 */
```

## 确定性语义

同一条字节流无论以整块、逐字节还是随机长度分块送入，都走同一条状态机路径，
因此下列结果与分块方式严格一致（由 `tests/fuzz_diff.c` 守护）：

- 握手消息边界与消息起始的绝对流偏移
- 告警的先后顺序与每条告警的偏移
- 错误类型与错误位置（绝对流偏移）
- 致命状态、已消费字节数与最终 `finish` 返回值

### 发布规则

- 只有完整接收并通过校验的记录才会进入内容解析；只有完整的握手消息才会触发
  `TLS_EV_HANDSHAKE`，半记录头、跨记录握手一律在内部缓冲，调用方看不到
  未校验完整的内容。
- 记录负载上限 16384 字节、握手消息上限 16384 字节，全部使用定长缓冲，任何
  声明长度都不会触发越界写；超长项只推进跳过计数并按声明长度重新同步。
- 合法记录之后识别能力自动恢复（例如坏版本/超长记录之后的正常握手仍可解析）。

### 错误分类

| 错误 | 偏移含义 | 是否致命 | 处理 |
| --- | --- | --- | --- |
| `TLS_ERR_BAD_VERSION` | 版本字段首字节 | 否 | 记录内容不解析，按长度跳过 |
| `TLS_ERR_OVERSIZED_RECORD` | 长度字段首字节 | 否 | 按声明长度跳过并重新同步 |
| `TLS_ERR_OVERSIZED_HANDSHAKE` | 握手长度字段首字节 | 否 | 跳过声明的握手体后继续 |
| `TLS_ERR_MALFORMED_ALERT` | 告警负载起始 | 否 | 跳过该记录后继续 |
| `TLS_ERR_TRUNCATED` | 流末尾 | 是 | 记录/握手未完整即 EOF |
| `TLS_ERR_ABRUPT_CLOSE` | 流末尾 | 是 | 完整边界结束但无 close_notify |

### 告警去重与关闭

告警按 `(level, description)` 在连接内去重，同一告警无论重复出现多少次只上报
一次；`close_notify(1,0)` 首次出现后连接标记为正常关闭，其后字节静默丢弃。
告警记录负载必须是 2 字节整数倍，否则上报一次畸形告警错误。

## 资源与性能预算

- 单连接状态 `sizeof(struct tls_parser)` 约 33 KiB，编译期静态断言不超过
  64 KiB（`TLS_PARSER_STATE_BUDGET`）。
- 一万个活跃解析器实测 RSS 增量约 324 MiB，低于 768 MiB 预算。
- 单核基准：整块约 2 GB/s、逐字节约 400+ MiB/s；在 64 MiB/s 的模拟输入下
  仍有 6 倍以上余量，满足“吞吐至少为输入速率 3.5 倍”。
- 定长缓冲 + 线性有界探测，热路径只做 `memcpy` 与整数运算，无动态分配。

## 扩展字段

`tls_ext_iter` 提供带边界的扩展区遍历器，永不读取 `[base, base+region_len)`
之外的内存；遇到剩余字节不足或声明长度越界时返回 -1，由调用方决定如何处理。
