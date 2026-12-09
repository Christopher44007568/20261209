# 20261209

## 流式 Top-K 重频候选统计器

事件时间滑动窗口内的前 K 高频键统计，支持乱序到达、窗口滑出与并发更新。

- 核心实现：`tracker.go`、`operations.go`
- 设计与复杂度：`DESIGN.md`
- 运行示例：`go run ./cmd/demo`
- 测试（含竞态检测与差分测试）：`go test -race ./...`
- 基准：`go test -bench=. -benchmem -run=^$ .`
