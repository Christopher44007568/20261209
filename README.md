# graphql_incremental

纯 Python 标准库实现的 GraphQL 增量响应解析器。支持 `multipart/mixed`
分帧、`incremental` 补丁、`@defer` / `@stream`、旧版
`deferSpec=20220824`（`path` + `label`）以及新版
`incrementalSpec=v0.2`（`pending` + `id` + `completed`）。

解析器不保留已完成的 wire 分片或原始 JSON，只在内存中维护合并后的结果、
待决补丁元数据和有上限的重复检测窗口。

## 契约

| 指标 | 实现 |
| --- | --- |
| multipart 切分 | 任意字节边界可切开 boundary、header、body、CRLF |
| 两版协议 | 支持旧版 `path`/`label` 与 v0.2 `pending`/`id`/`completed` |
| 乱序完成 | 可先收到 `hasNext:false` 或完成记录，再收到迟到补丁 |
| 写入顺序 | 按路径记录写入版本；旧补丁不会覆盖较新结果 |
| 重复补丁 | 精确重复检测 + 有限 LRU；重复 defer 标签按 `(label,path)` 首次生效 |
| 重复标签 | 同一标签不会再次改变同一 defer 目标；stream 的重复块不重复追加 |
| 完成门控 | 只要有 pending 未完成或缺数据，`complete` 永远为 false |
| 失败隔离 | 补丁级 `errors` 只影响该路径，其他补丁继续合并 |
| 内存 | 已完成 part 立即释放；默认不保存补丁历史 |
| 延迟 | 本机基准 p95 约 `2.2 ms`，门槛 `< 200 ms` |

## 快速使用

```python
from graphql_incremental import IncrementalParser

parser = IncrementalParser(
    content_type='multipart/mixed; boundary="graphql"; deferSpec=20220824'
)
for wire_chunk in response_chunks:
    parser.feed(wire_chunk)

result = parser.finish()
print(result.data)
print(result.labels)       # label -> 唯一路径
print(result.paths)
print(result.complete)
```

如果 JSON payload 已经由上层拆好，可直接推入对象；该接口允许 payload
乱序到达：

```python
from graphql_incremental import IncrementalParser

parser = IncrementalParser(keep_patch_history=True)
parser.feed_payload(initial_payload)
parser.feed_payload(late_patch_payload)
parser.feed_payload(terminal_payload)
result = parser.finish()
```

便捷函数：

```python
from graphql_incremental import parse_multipart, parse_payloads

result = parse_multipart(chunks, boundary="graphql")
result = parse_payloads(payloads, expected_patches=[("details", ("user",))])
```

命令行可从文件或 stdin 读取完整 multipart 响应：

```bash
python3 -m graphql_incremental response.bin \
  --content-type 'multipart/mixed; boundary="graphql"'
```

## 合并与完成语义

- `data` 补丁按 `path` 深合并对象；`items` 补丁追加到目标列表。
- 每个字段保存最近写入版本。v0.2 补丁的版本来自 `pending` 声明顺序，因此
  较老 pending 即使晚到也不会覆盖较新的字段。
- `hasNext:false` 只表示终止帧已到，不等价于完成。只有全部 pending 都已
  `completed` 且每个 pending 至少收到 data/items 或补丁级 error 时，
  `complete` 才为 true。
- 缺失补丁时 `snapshot().complete` 为 false，`finish()` 抛出
  `MissingIncrementalPatch` / `IncompleteResponse`，不会发布伪完成结果。
- 旧版协议没有显式 pending 清单。如需在旧版格式上检测“某个补丁完全未到”，
  可传 `expected_patches=["label"]` 或 `[("label", ("path",))]`。
- `completed` 中带 `errors` 的失败补丁会记为 failed；其他补丁照常应用。
- `keep_patch_history=False`（默认）只保留计数与 label/path 汇总；
  需要逐补丁审计时设为 true。

## 验证

```bash
python3 -m unittest discover -s tests -v
python3 benchmarks/benchmark.py
```

基准报告写入 `artifacts/benchmark.json`。当前容器实测：

```text
p50=0.796 ms  p95=2.237 ms  p99=4.014 ms  max=4.340 ms
2002 parts   retained=204.2 KB  peak=225.3 KB
20002 parts  retained=204.3 KB  peak=278.9 KB  (retained growth=76 bytes)
```

环境负载会改变绝对延迟，但测试与基准均把门槛写成可执行断言：
p95 `< 200 ms`，完成分片数从 2k 增至 20k 时保留内存增长 `< 64 KB`。
