# xml - 流式 XML 事件解析库

零依赖、零动态内存分配的 C11 增量式（SAX 风格）XML 解析器。

## 保证

- **任意边界切块**：标签、属性、CDATA、注释、PI、DOCTYPE、命名空间声明可以跨任意
  feed 边界到达；同一文档在任意切块大小下产生**完全相同**的事件流
  （`tests/test_xml.c` 的 `check_chunk_invariant` 与 `tests/fuzz_xml.c` 验证）。
- **错误位置一致**：所有良构性错误（标签不匹配、非法实体、未闭合、未绑定前缀等）
  以 1 起始的 行:列 报出，行列只取决于字节流，与切块无关。
- **有界工作集**：`sizeof(xml_parser) = 133,696 字节 < 256 KB`，解析器无任何
  malloc；内存占用与输入大小无关。代价是单个 token（一个标签、一段文本等）
  不得超过 `XML_BUF_SIZE`（64 KB），超出时确定性地在 token 起点报
  `XML_E_TOKEN_TOO_LONG`。
- **吞吐**：扫描为 O(n)，与 feed 切块大小无关。基准（`make bench`，x86-64, -O2）
  约 500 MB/s（~2 ns/字节），可跟上约 125 MB/s（1 Gbps）的输入速率并保留 4 倍余量。

## 事件

`XML_EVT_START_ELEMENT` / `END_ELEMENT`（含解析后的命名空间 URI 与属性数组）、
`XML_EVT_TEXT`（实体已解码、行尾已规范化）、`XML_EVT_CDATA`、`XML_EVT_COMMENT`、
`XML_EVT_PI`、`XML_EVT_START_NS` / `XML_EVT_END_NS`（前缀绑定进入/离开作用域）。

## 用法

```c
xml_parser p;
xml_parser_init(&p);
xml_event e;
for (;;) {
  int rc = xml_parser_next(&p, &e);
  if (rc == XML_HAVE_EVENT) { /* 处理 e */ continue; }
  if (rc == XML_NEED_DATA) {
    size_t got = xml_parser_feed(&p, buf, n);  /* 返回实际接收的字节数 */
    if (got == 0 && 输入结束) xml_parser_finish(&p);
    continue;
  }
  /* rc == XML_DONE 或 XML_ERROR（查 p.err_code / err_line / err_col） */
  break;
}
```

`feed()` 只接收缓冲区内剩余空间的字节数并返回该数量；在再次 feed 前用
`xml_parser_next()` 取走事件即可。事件中的指针在下一次 `next()`/`feed()` 前有效。

## 限制

- 单 token ≤ 64 KB（`XML_BUF_SIZE`，编译期可调）。
- 嵌套 ≤ 128 层，属性 ≤ 32 个/元素，命名空间 URI ≤ 256 字节。
- 假定 UTF-8 输入（不验证多字节序列合法性）；列号按字节计。
- DOCTYPE 内部子集原样跳过（不解析其中的标记声明）。

## 构建

```
make test   # 单元测试（含 ASan/UBSan）+ 随机切块自洽性 fuzz
make bench  # 吞吐基准
```
