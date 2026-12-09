# 多阶段微批流水线执行器

一个用 Go 实现的多阶段流水线执行器，面向微批（micro-batch）处理，重点保证
批次正确性、可恢复性和有界资源占用。

## 设计目标与对应保证

| 目标 | 机制 |
| --- | --- |
| 微批重排后输出仍绑定正确批次 | 每条记录封装在不可变帧 `Envelope{BatchID, Seq, Attempt}` 中，阶段代码无法改写帧；队列允许乱序，sink 按帧归属提交 |
| 取消后无悬挂任务 | 选择性取消走账本状态机；全局取消用 `context` 解除所有阻塞；每条许可证在终结边恰好释放一次 |
| 恢复后输出归属正确 | 瞬时错误与 panic 都在**同一个 envelope** 上原地重试，帧字段不变；耗尽重试才把批次标记为失败 |
| 悬挂任务为零 | `Wait()` 等待全部 worker 与 sink 排空，并对账残留 active 批次；测试断言许可证归零、无 outstanding 批次、无 goroutine 泄漏 |
| 稳态吞吐 ≥ 单阶段 80% | 每阶段固定 worker 池 + 有界队列形成连续流水线；公平基准测试（等量总工作量）实测约为单阶段参考的 1.8–2.2 倍 |
| 内存峰值受固定预算约束 | 全局加权信号量 `Budget`，`MaxInflight` 是同时在途记录的硬上限；入口在预算耗尽时阻塞，天然背压 |

## 组件

- `pipeline.go`：`Record`、不可变 `Envelope`、`Stage`、`Config` 等核心类型。
- `budget.go`：基于有界 channel 的计数信号量，记录在途高水位 `PeakInflight`。
- `ledger.go`：批次生命周期状态机（active → committed/canceled/failed），
  转移用 CAS，杜绝重复提交或复活已取消批次。
- `worker.go`：每阶段 worker 池、有序的分阶段关停、原地重试与 panic 恢复。
- `sink.go`：唯一的终结点。统计每批到达的记录与终止标记，按批完整到齐后
  原子提交，并负责每条记录许可证的唯一一次释放。
- `executor.go`：装配、入口提交（背压）、取消与关停编排。

## 许可证（内存预算）生命周期

记录在进入入口前获取一个许可证，之后在阶段间传递的是同一份许可证所有权；
无论成功提交、取消丢弃、重试耗尽还是关停中断，都由 sink（成功/失败）或
worker 的关停分支释放，且通过 `Envelope.done` 保证幂等。因此在途记录数永不
超过 `MaxInflight`，且 `Wait()` 返回后在途数恒为零。

## 分阶段关停，无 goroutine 泄漏

每个阶段有独立的 worker 等待组；feeder 等待本阶段 worker 全部退出后再关闭
下游队列，下阶段的 `range` 随之终止，形成自前向后的有序级联。sink 在最后一个
阶段队列关闭、所有 worker 退出后关闭终结通道。

## 运行验证

```sh
go test -race ./...        # 全部正确性测试（含竞态检测）
go test -v -run TestThroughputMeetsEightyPercent
go test -run '^$' -bench . # 吞吐基准
```

关键测试：

- `TestReorderingKeepsBatchBinding`：确定性制造批次间乱序，断言每条输出的
  阶段链与 `BatchID/Seq` 完全正确、无重复无丢失。
- `TestSelectiveCancelDrainsCleanly` / `TestGlobalCancelReleasesEverything`：
  取消后零悬挂、许可证归零、存活批次仍正确提交。
- `TestTransientRetryRecoversAndKeepsFraming` / `TestPanicIsRecoveredAndRetried`
  / `TestRetryExhaustionFailsBatchAndReleasesPermits`：恢复路径与批次归属。
- `TestMemoryBudgetIsNeverExceeded`：1000 条记录、预算 12，峰值永不超限。
- `TestNoGoroutineLeak`：多轮含取消的完整生命周期后 goroutine 数回落。
- `TestThroughputMeetsEightyPercent`：等量工作量下流水线吞吐不低于单阶段 80%。
