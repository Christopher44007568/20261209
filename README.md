# 20261209

多 worker 训练聚合组件（numpy + multiprocessing，纯 CPU）。

## 设计

各 worker 持有大小可不一致的数据分片，每步上报**未归一化的和统计量**
`(loss_sum, grad_sum, n_samples)`；主进程按样本数加权聚合：

- 损失：`L = Σ_i loss_sum_i / Σ_i n_i`
- 梯度：`G = Σ_i grad_sum_i / Σ_i n_i`

这与全量 batch 的单进程结果在数学上完全一致（仅剩浮点舍入误差），
避免了"对各 worker 均值再取平均"在小分片上产生的偏置。

## 结构

- `distributed_agg/model.py` — 单隐层 MLP（tanh + MSE），和式损失/梯度
- `distributed_agg/partition.py` — 不均匀分片划分
- `distributed_agg/aggregator.py` — 按样本数加权的损失/梯度聚合
- `distributed_agg/worker.py` — 常驻 worker 进程循环
- `distributed_agg/trainer.py` — `MultiWorkerTrainer`（同步数据并行）
- `distributed_agg/baseline.py` — `SingleProcessTrainer`（正确性/性能基线）

## 测试

```bash
python3 -m unittest discover -s tests -v
```

- 正确性：2/4/8 worker 在不均匀分片下，多步训练后参数相对误差 ≤ 1e-5
  （实测 ~1e-14）；另含有限差分梯度校验与"朴素均值会出错"的对照用例。
- 性能：单步耗时 ≤ 基线的 1.3 倍（实测 2/4/8 worker 约为 0.6x/0.4x/0.3x）。
