# 20261209

Repository initialized for 20261209.

## 异步参数更新服务

从零实现的有界陈旧度异步参数更新服务（纯标准库，无第三方依赖）。

- 有界陈旧度（0/2/4）下参数与可复现同步参考的相对偏差 ≤ 1e-4
- 每条更新精确应用一次，重复提交不累加
- 回退 worker 的旧参数全量写被拒绝，无法覆盖新参数
- epoch 版本切换并失效旧更新与回放缓存
- 有界队列 + 在途背压，无无界队列、无静默丢弃
- 回放/快照缓存 ≤ 2 × 活跃参数量
- 回滚、重复累加、损失振荡由完整性守卫检测，触发即判定加速无效
- 确定性逻辑时钟给出可复现吞吐证据，s=2 ≈ 1.93×、s=4 ≈ 2.16×

运行：

```bash
python3 acceptance.py
python3 -m unittest discover -s tests
```

设计细节见 `DESIGN.md`，验收数据见 `artifacts/acceptance_report.json`。
