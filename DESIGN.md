# 异步参数更新服务设计说明

纯 Python 标准库实现（无第三方依赖），提供有界陈旧度的异步参数更新、
精确一次应用、回退防护、版本切换与可复现的吞吐证据。

## 模块结构

- `async_param_service/server.py`：参数服务器。单锁串行化所有提交，维护
  单调递增的 `(epoch, version)`、有界 LRU 回放缓存、有界快照缓存。
- `async_param_service/worker.py` / `runner.py`：pull-compute-push worker 与
  真实线程编排。在途更新由 `InFlightRegistry` 限容，形成背压；每条更新要么
  精确应用一次，要么计入显式计数器，绝不静默丢弃。
- `async_param_service/simulator.py`：确定性逻辑时钟模拟器。`staleness=0`
  走 BSP 轮障（与同步参考位级一致）；`staleness>0` 走 SSP 时钟门控，门控
  必然可解除（最慢 worker 永远不会被门控），无死锁、无重算浪费。
- `async_param_service/reference.py`：严格同步参考，顺序可复现。
- `async_param_service/schedule.py`：`(worker, round) -> 样本` 的确定性映射，
  保证同步与异步看到完全相同的数据序列。
- `async_param_service/guards.py`：参数回滚、重复累加、损失振荡三类完整性
  守卫，触发即抛 `IntegrityViolationError`，使整项加速结果无效。
- `async_param_service/bounded.py`：固定容量队列与在途登记表，杜绝无界缓冲。

## 关键语义

### 有界陈旧度

更新携带拉取时的 `(epoch, base_version)`。提交时要求
`current_version - base_version <= staleness`，否则拒绝/阻塞。`staleness=0`
即严格串行，模拟器在该模式下与同步参考逐位一致。

### 精确一次（重复提交）

每条更新有稳定 `update_id`，重试期间身份不变。服务器用有界回放缓存去重，
重复投递抛 `DuplicateUpdateError` 且不会二次累加。缓存只存元数据（身份 +
epoch/version），不存参数级载荷。

### worker 回退防护

全参数写 `push_full` 仅当基于当前 epoch 的最新版本时才接受；回退 worker
基于旧版本的写入抛 `RollbackRejectedError`，旧参数无法覆盖新参数。

### 版本切换

`switch_epoch` 推进 epoch、清空回放与快照缓存，旧 epoch 的更新一律以
`EpochExpiredError` 拒绝，从机制上杜绝旧 epoch 数据写入新版本。

### 内存预算

快照按参数槽计费，回放条目按单槽元数据计费。容量在构造时按
`总缓存 <= 2 × 活跃参数量` 推导并在每次提交后校验。极小维度（参数槽本身
少于 `staleness+1` 条元数据）属于物理不可行配置，构造期显式报错。

## 吞吐证据的诚实性

加速比来自 SSP 对掉队者（straggler）空闲时间的摊销，而非无界队列或丢弃
更新。计算时长由带种子的双峰模型 `straggler_duration` 声明，完全可复现；
被门控阻塞的提交计入 `blocked_events`，每条更新最终都会应用。

## 运行方式

```bash
python3 acceptance.py                 # 端到端验收，生成 artifacts/acceptance_report.json
python3 -m unittest discover -s tests # 20 个单元/集成测试
```

## 验收结果（8 workers × 400 轮，dim=8）

| 陈旧度 | 与同步参考相对偏差 | 相对严格同步加速比 |
| --- | --- | --- |
| 0 | 0.0（位级一致） | 1.00×（基线） |
| 2 | ≈ 1.2e-15 | ≈ 1.93× |
| 4 | ≈ 1.0e-15 | ≈ 2.16× |

固定增量工作负载在三种陈旧度下相对偏差均为 ~1e-15；所有缓存配置实测
`total_cached <= 2 × active_params`。
