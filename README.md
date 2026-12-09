# 分布式 BatchNorm 统计同步组件

基于 PyTorch(gloo 后端）实现的分布式 BatchNorm 运行统计同步组件，
保证各 worker 在 batch 数量不均、空 batch、训练中断恢复后，
`running_mean` / `running_var` 仍收敛到完全一致的状态。

## 设计

- **有界通信**：每层每步仅一次 `all_reduce(SUM)`，载荷为 `2*C+1` 个
  float64(通道和、平方和、样本数）。通信量与常驻内存都是 O(C),
  不随 worker 数增长（不使用 all-gather)。
- **计数加权**：全局 batch 统计按样本数加权，空 batch 贡献恰好为零；
  worker 间 batch 大小不均、甚至某些 step 为空都不影响结果。
- **短批次不动量**:`ref_batch_size` 生效时，单步有效动量为
  `1 - (1 - momentum) ** (n / ref_batch_size)`，短批次按比例少动、
  空批次完全不动 running 统计。
- **划分不变模式**:`momentum=None` 时采用 Chan 并行合并（Welford 的
  分布式推广），最终 running 统计对任意 batch 划分严格不变。
- **中断恢复**:`save_checkpoint` 由 rank 0 原子写（tmp + rename）并加
  barrier;`load_checkpoint` 使所有 rank 恢复同一状态；数据由
  `(seed, step, rank)` 确定性生成，续跑复现相同 batch 序列。

## 精度

统计链路全程 float64 累加。测试
`tests/test_sync_bn.py::test_cross_worker_consistency_and_baseline_parity`
验证分布式结果与单机基准（`run_single_machine_baseline`）的相对误差
<= 1e-7（实测 ~1e-15 量级）。

## 运行

```bash
python3 -m pytest tests/ -q          # 正确性 / 恢复 / 内存测试
PYTHONPATH=. python3 benchmarks/throughput.py   # 吞吐基准
```

吞吐基准对比单机未同步版本与 4 worker 同步版本的聚合吞吐，
要求加速比 >= 1.25（实测 ~2.2-2.5x，同步开销 ~23%，随模型增大而降低）。

## 范围说明

- 组件只负责 BN 统计同步；权重梯度同步（DDP）不在范围内，测试与基准
  中 `lr=0` 以保证各 worker 权重一致。
- 多节点场景把 `init_process_group` 的 init_method 换成对应 rendezvous
  即可，组件本身与拓扑无关。
