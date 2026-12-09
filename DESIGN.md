# 流式 Top-K 重频候选统计器

## 目标

- 在持续数据流上维护事件时间滑动窗口内频次最高的前 K 个键。
- 支持乱序到达、窗口滑出驱逐和并发更新，名单在任意时刻一致。
- 单次写入/查询延迟远低于 20 ms；状态为活跃键数与窗口分片数的固定倍数。

## 数据结构

1. **分片窗口（pane）**：窗口被切成定宽 tumbling pane，每个 pane 保存
   `map[key]count`。pane 完全滑出窗口时整段驱逐，避免为每个事件设置
   过期计时器，pane 数量恒为 `ceil(WindowSize/PaneWidth) + 容忍分片`。
2. **窗口聚合计数**：`totals map[key]int64` 是所有存活 pane 的实时求和，
   写入增量加、驱逐增量减，查询无需重放窗口。
3. **最大堆排名**：每个活跃键对应一个堆节点，堆按计数降序、键升序排列，
   保证并列时排名确定。堆节点数严格等于活跃键数。
4. **水位线**：`watermark = 已接收最大事件时间 - MaxLateness`。早于水位线
   的事件视为迟到并丢弃；只有被接收的事件才能推进水位线。

## 关键语义

- **乱序**：事件按 pane 索引归入对应分片，迟到但未越过水位线的事件仍可
  写入历史 pane，并同步修正聚合计数与堆。
- **滑出**：pane 结束时间 `(idx+1)*PaneWidth <= watermark-WindowSize`
  时驱逐；计数归零的键从聚合表和堆中删除。
- **一致性**：插入、驱逐、排名更新在同一把互斥锁内原子完成；`TopK` 用
  RLock 做只读最佳优先堆遍历，不修改堆结构，读路径不会观察到中间态。
- **确定性**：计数相同按键字典序排序，并发与乱序不影响最终名单。

## 复杂度与状态上界

| 操作 | 时间 | 说明 |
| --- | --- | --- |
| `Add` | 均摊 `O(log N)`，驱逐按 pane 摊还 | `N` 为活跃键数 |
| `TopK` | `O(K log K)` | 只读堆遍历，与活跃键总数无关 |
| 驱逐 | 每 pane 只处理一次，整体摊还线性 | |

状态规模：

- pane 数：`O(WindowSize/PaneWidth)`，与总事件量无关。
- 计数与堆节点：各一份，均为 `O(N)`，堆外无按 K 的额外副本。
- 总空间：`O(N + WindowSize/PaneWidth)`，是活跃键数的固定倍数加常量分片。

## 基准（本机）

```
BenchmarkAdd-20    ~206 ns/op   0 allocs/op（稳态）
BenchmarkTopK-20   ~775 ns/op   仅结果切片分配
```

均比 20 ms 预算低四个数量级以上。

## 使用

```go
tr, _ := topk.New(topk.Config{
    K:           10,
    WindowSize:  10 * time.Second,
    PaneWidth:   time.Second,
    MaxLateness: time.Second,
})
tr.Add(eventTime, key)
for _, item := range tr.TopK() {
    // item.Key, item.Count
}
```

可运行示例：`go run ./cmd/demo`；测试：`go test -race ./...`。
