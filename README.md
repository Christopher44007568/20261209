# JSON-RPC Batch Correlator

零依赖的 Node.js ESM 关联器，用于把交错到达的 JSON-RPC 单条响应或批量响应绑定回原请求。核心表是按 JSON-RPC `id` 索引的 `Map`，注册、查找和释放均为 O(1)。

## 需求对应

- **多请求/响应交错**：多个批次可以先后注册；`feed()` 同时接受单个响应和响应数组，不要求同一批请求连续完成。
- **正确绑定**：严格按响应 `id` 查找待决请求，不依赖到达顺序、数组位置或 FIFO。支持 string、finite number 和 `null` ID。
- **重复响应为零次重复交付**：首个匹配响应删除待决项并只结算一次 Promise；同批重复 ID 与最近完成 ID 的重复响应会被标记为 `duplicate`，不会再次 resolve。
- **100 ms SLO**：基准中 20,000 个请求的关联处理 p95 约 `0.002 ms`；真实交错波次的注册到匹配 p95 约 `2.5 ms`。`test/performance.test.js` 会断言 p95 `< 100 ms`。
- **内存随未完成请求数有界**：待决项只存在于 `_pending`，匹配、超时、取消或关闭后立即删除。50,000 个待决请求实测约 `712 bytes/请求`；另有固定容量的已完成 ID LRU，默认最多 1024 项，可设为 `0` 关闭。

## 运行

```bash
npm test          # 20 个 node:test 用例（含随机交错模糊测试）
npm run bench     # 延迟、吞吐、内存基准并写 artifacts/benchmark.json
npm run example   # 交错批次与重复响应演示
npm run check     # 所有 JS/MJS 语法检查
```

运行环境为 Node.js >= 20；不使用第三方依赖。

## 快速开始

```js
import { JsonRpcCorrelator } from './src/index.js';

const correlator = new JsonRpcCorrelator({
  timeoutMs: 5_000,
  duplicateCacheSize: 1024
});

const request = { jsonrpc: '2.0', id: 'order-42', method: 'orders.get', params: { id: 42 } };
const responsePromise = correlator.register(request);

// 传输层解析出任意 JSON-RPC 消息后调用；响应可以来自另一个批次。
const outcomes = correlator.feed([
  { jsonrpc: '2.0', id: 'other-1', result: { ok: true } },
  { jsonrpc: '2.0', id: 'order-42', result: { order: { id: 42 } } }
]);

const response = await responsePromise;
console.log(response.result.order.id); // 42
console.log(outcomes.map((item) => item.status)); // ['unknown', 'matched']
```

`examples/interleaved.mjs` 展示了两个请求批次、通知、乱序单条/批量响应和重复响应的完整流程。

## 核心 API

### `new JsonRpcCorrelator(options?)`

| 选项 | 默认值 | 说明 |
| --- | --- | --- |
| `timeoutMs` | `0` | 默认请求超时；`0` 表示不超时。单次 `track()` 可覆盖。 |
| `maxPending` | `Number.MAX_SAFE_INTEGER` | 最大并发待决请求数，超过后注册抛 `CorrelatorCapacityError`。 |
| `duplicateCacheSize` | `1024` | 最近完成 ID 的 LRU 容量，仅用于识别跨消息重复；`0` 关闭。 |
| `duplicatePolicy` | `'ignore'` | 重复响应返回 `duplicate`；设为 `'throw'` 时抛 `DuplicateResponseError`。 |
| `unknownPolicy` | `'ignore'` | 无待决请求的响应返回 `unknown`；设为 `'throw'` 时抛 `UnknownResponseError`。 |
| `validateMessages` | `true` | 校验 JSON-RPC ID、`jsonrpc`、`result/error` 互斥和 error 结构。 |
| `onMatched` / `onDuplicate` / `onUnknown` / `onTimeout` / `onCancel` | `null` | 同步观察回调。 |

### 注册请求

- `track(request, options?)` 返回 `CorrelationHandle`，包含 `id`、`request`、`promise`、`settled`、`cancel(reason?)`，并可直接 `await handle`。
- `register(request, options?)` 直接返回响应 `Promise`；响应消息原样 resolve，JSON-RPC `error` 也作为正常响应值返回，而不是 reject。
- `trackBatch(requests, options?)` / `registerBatch(requests, options?)` 接受 JSON-RPC 批次数组；没有 `id` 的通知返回 `null`/`null` Promise，且整批 ID 冲突时原子拒绝，不注册部分请求。

`track()` 的 `options` 支持 `{ timeoutMs, signal }`；`signal` 可以是 `AbortSignal`，中止后以 `signal.reason` reject 并删除待决项。

### 投递响应

- `feed(message)`：接受对象或数组，始终返回与输入消息对应的 `outcome[]`。非响应消息（例如对端请求/通知）返回 `{ status: 'ignored' }`。
- `handleResponse(response)`：处理单个已解析响应，返回一个 outcome。
- `feedJson(text)`：解析 JSON 字符串后调用 `feed()`；JSON 语法错误归一为 `InvalidJsonRpcMessageError`。
- `cancel(id, reason?)`：取消指定待决请求，返回是否存在。
- `close(reason?)`：拒绝并清理全部待决请求；关闭后 `track()` 抛 `CorrelatorClosedError`。
- `has(id)`、`pendingCount`、`closed`、`stats` 提供状态；`stats` 包含注册、匹配、重复、未知、超时、取消和峰值待决数。

Outcome 的 `status` 可能是 `matched`、`duplicate`、`unknown` 或 `ignored`；匹配结果包含 `response`、原始 `request` 和 `latencyMs`（从注册时间戳到匹配的墙钟毫秒）。

## 正确性与去重语义

关联过程是同步的，因此同一个事件循环内不会出现两个响应同时消费一个待决项：

1. `track()` 以请求 `id` 写入 `_pending`；同一 ID 已有未完成请求时抛 `DuplicatePendingIdError`。
2. 响应到达时只按 `response.id` 查 Map，不使用批次下标或到达顺序。
3. 命中后立即把条目从 Map 删除、清理定时器/Abort 监听，再 resolve 一次。
4. 同一批数组中重复的 ID 在顺序处理时直接返回 `duplicate`；跨消息重复若仍在 LRU 中也返回 `duplicate`。
5. 已完成 ID 超过 `duplicateCacheSize` 后会被 LRU 淘汰；迟到重复仍找不到待决项，只会成为 `unknown`，不可能再次完成请求。
6. 超时、`AbortSignal`、`cancel()` 和 `close()` 同样先删除条目再 reject，避免定时器或监听器持有请求。

JSON-RPC 响应只包含 `id`，因此调用方应保证同一关联会话中并发未完成请求的 ID 唯一；顺序复用 ID 是允许的，但不应让旧响应在新同 ID 请求仍未完成时到达。这是协议 ID 路由本身的约束。

## 性能与内存验证

本机使用 Node.js `v24.22.3`、`npm run bench`（`node --expose-gc`）的参考结果：

| 场景 | p50 | p95 | p99 | max |
| --- | ---: | ---: | ---: | ---: |
| 20,000 次 `handleResponse` 关联处理 | 0.0007 ms | 0.0016 ms | 0.0029 ms | 0.4342 ms |
| 全量注册后乱序匹配的注册→匹配 | 33.765 ms | 47.633 ms | 51.058 ms | 53.644 ms |
| 40 个 500 请求波次交错处理 | 0.0006 ms | 0.0014 ms | 0.0030 ms | 1.9778 ms |
| 交错波次注册→匹配 | 1.113 ms | 2.512 ms | 3.002 ms | 3.647 ms |

原始关联循环吞吐约 `594,308 responses/s`。内存夹具注册 50,000 个带少量参数的待决请求后，堆增长约 `33.95 MiB`，即约 `712 bytes/pending`；基准预算为 `4096 bytes/pending`。完整 JSON 报告写入 `artifacts/benchmark.json`，阈值失败时基准进程以非零码退出。

这些数字来自当前共享容器和并行任务负载，绝对耗时会随机器变化；但关联热路径只有一次 Map 查找、删除和结果构造，p95 距离 100 ms 阈值有极大余量。`test/performance.test.js` 还在 `npm test` 中执行较小规模的 p95 断言，防止后续优化破坏 SLO。

## 项目结构

- `src/correlator.js`：`JsonRpcCorrelator`、`CorrelationHandle`、消息校验和分位数无关的核心状态机。
- `src/errors.js`：稳定错误码与错误类型。
- `src/ids.js`：数字、字符串和 UUID 风格 ID 生成器。
- `src/index.js`：公共导出。
- `test/correlator.test.js`：交错绑定、批次、重复交付主流程。
- `test/edge-cases.test.js`：未知消息、严格策略、校验、原子批量注册和 LRU 淘汰。
- `test/fuzz-correlation.test.js`：100 组确定性种子的随机批次分块、事件顺序和重复事件。
- `test/lifecycle.test.js`：超时、AbortSignal、取消和关闭。
- `test/performance.test.js`：100 ms p95 SLO 与待决表伸缩测试。
- `bench/bench.js`：延迟分位、吞吐、内存和报告生成。
- `examples/interleaved.mjs`：可运行的交错批次演示。

## 范围

该库处理已解析的 JSON-RPC 值和批次数组；不负责 TCP/WebSocket 帧切分、JSON 字节流增量解析或实际网络发送。需要从文本输入时使用 `feedJson()`，或由上层流解析器先切出完整 JSON 消息。它也不把 JSON-RPC `error` 转成 rejected Promise，以便调用方用统一的 `await`/结果对象处理协议错误。
