# arrowipc — 从零实现的 Arrow IPC 流式读取器

纯 Go 标准库实现的 Arrow IPC streaming reader，无任何第三方依赖。读取器从任意
`io.Reader` 增量解析 Schema、DictionaryBatch、RecordBatch 以及 EOS 之后的尾部
数据，允许输入以任意字节边界分块到达。

## 设计目标与落实方式

| 需求 | 实现 |
| --- | --- |
| 任意字节边界解析 | `reader.go` 用 `io.ReadFull` 逐字段读取帧头、metadata、body，不假设一次 Read 返回完整消息；metadata 按 8 字节对齐并显式跳过填充 |
| 批数量/列类型/空数组不错位 | `validate.go` 用预序 DFS 同时消费 FieldNode 与 Buffer，节点数、缓冲区数逐项核对；嵌套类型只计自身缓冲区（list 只拥有 offsets，子缓冲区归子节点） |
| 输出与基准逐列一致 | 测试侧用独立实现的 FlatBuffers 编码器 `internal/ipcbuild` 生成黄金文件，读取器逐单元格按确定性生成函数比对（含 null、嵌套、字典） |
| 单流吞吐 ≥ 500 MB/s | 零拷贝 body 视图、metadata 缓冲复用、无反射；实测约 3.1 GB/s（见下文基准） |
| 峰值内存 ≤ 单批两倍 | 同一时刻只保留当前批 body（缓冲复用），字典单独持有；`MaxLiveBytes` 实测约为单批的 1.02 倍 |
| 可延迟发布换完整校验 | `Next()` 在返回 RecordBatch 前完成全部结构校验，校验失败则整批不发布 |
| 不用全文件驻留换吞吐 | 全程流式，只保留当前帧；无 `ReadAll` 聚合输入（仅在 EOS 后收集尾部字节） |
| 零行批次 | 零长度缓冲区、零节点长度均有专门分支，不会与后续批次错位 |
| 字典列 | 按 dictionary id 解析、支持替换与 delta 合并；字典在引用前必须已定义，否则报错 |
| 字段顺序变化 | 列既可按下标也可按 `ColumnByName` 访问；重排序测试按名称逐列核对 |
| 批边界与列边界逐项核对 | FieldNode 数、Buffer 数、offset 单调性、nullCount 与位图、缓冲区越界/对齐全部校验 |

## 支持类型

Null、Boolean、Int(8/16/32/64, 有/无符号)、Float(16/32/64)、Utf8、LargeUtf8、
Binary、LargeBinary、FixedSizeBinary、Date、Time、Timestamp、Duration、
Decimal128/256、List、LargeList、FixedSizeList、Struct，以及字典编码列。

压缩 body、view/run-end/list-view 等未实现特性在 Schema 特性位阶段即显式返回
`ErrUnsupported`，不会静默错位。

## 目录结构

- `fb.go` / `fbmeta.go`：无分配的 FlatBuffers 读取层与 Arrow schema 常量
- `types.go` / `array.go`：逻辑类型、零拷贝数组与访问器
- `parse_schema.go`：Schema/Field/字典编码解析
- `reader.go`：帧拆分、任意字节边界、内存记账、尾部数据捕获
- `message.go`：Message 分发（Schema/Dictionary/RecordBatch）
- `validate.go`：节点/缓冲区布局规划与结构校验
- `build_batch.go` / `dict_merge.go`：批次物化、校验、字典合并
- `internal/ipcbuild/`：测试专用的独立 FlatBuffers + IPC 编码器
- `cmd/ipcinspect/`：流式检查工具，不把整个文件读入内存

## 运行测试与基准

```sh
go test ./...                 # 全部功能、边界、损坏、模糊测试
go test -race ./...           # 竞态检测
go test -bench=. -run=^$      # 吞吐基准
go run ./cmd/ipcinspect testdata/golden.arrow
```

本机实测（Intel Core Ultra 7 265K）：

- 吞吐：约 3.1 GB/s，远超 500 MB/s 目标
- 峰值保留载荷：约为最大单批的 1.02 倍，低于 2 倍上限

## 校验失败即整批拒绝

`Next()` 在发布一个 RecordBatch 之前会校验：FlatBuffers 边界、metadata 版本、
FieldNode 数量与 nullCount、每个缓冲区的偏移/长度/8 字节对齐、偏移数组单调且不
越界、嵌套子数组长度、列表末偏移与子长度一致、字典先定义后使用。任何一项失败都
返回 `ErrCorrupt`/`ErrUnsupported`，不会发出半成品批次。
