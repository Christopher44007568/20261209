# ckptool — 分片训练检查点工具

面向分布式训练的检查点库：一次保存为**与 worker 拓扑无关**的分片格式，
之后可用**任意 worker 数**恢复，模型与优化器状态逐位一致。

## 特性

- **分片保存**：模型 + 优化器全部张量按字节均衡打包进固定大小的分片，
  并行写入（`os.pwrite`），临时目录 + 原子替换，写坏不留半成品。
- **跨 worker 数恢复**：每个张量按扁平元素区间切分给 N 个 worker
  （过小张量自动复制），保存一次即可用 1/2/4/8… 任意 worker 数恢复；
  分片边界按 128B 对齐，绝不劈开张量元素。
- **合并**：`merge` 把分片检查点流式合并为单分片检查点（恒定内存），
  合并后仍可任意重分片。
- **完整性**：manifest 摘要 + 每个校验块 sha256 + 每张量 sha256 三级校验。
  恢复时按块校验（允许为完整性多做计算）；**任何状态缺失或损坏都会
  抛出 `CheckpointIntegrityError`，该次恢复无效、时间收益不计**。
- **快速恢复**：worker 切片边界与校验块对齐（零读取放大），完整块经
  `os.preadv` 零拷贝直接读入目标张量并就地进行 sha256 校验。

## 布局

```
ckpt/
  manifest.json        # 格式版本、张量索引、分片索引、块级 sha256、manifest 摘要
  shards/shard-00000.bin ...
```

## 用法

```python
from ckptool import save_sharded, load_sharded, gather, merge

save_sharded(state, "ckpt", num_shards=8, step=1000)   # state: name -> ndarray/tensor

# 用 W 个 worker 恢复（与保存时的分片数无关）
parts = [load_sharded("ckpt", num_workers=W, worker_rank=r) for r in range(W)]
full = gather(parts)          # 重建完整状态并逐张量校验 sha256

merge("ckpt", "ckpt-merged")  # 合并为单分片检查点
```

PyTorch（模型 + 优化器状态结构、类型完整保留）：

```python
from ckptool.torch_adapter import save_torch, load_torch
save_torch(model, optimizer, "ckpt", step=1000)
load_torch("ckpt", model, optimizer, num_workers=4)   # 任意 worker 数
```

CLI：`python -m ckptool info|verify|merge|convert`（`convert` 将 `.pt` 转为分片格式）。

## 基准（benchmarks/bench_restore.py）

对照朴素模式（每个 worker 各自 `torch.save` 全量副本、恢复时各自 `torch.load`），
worker 以独立进程并发恢复（模拟真实分布式场景），取中位数：

| 配置 | 恢复时间降低 | 存储膨胀 |
|---|---|---|
| 252 MiB, W=1 | 49% | 0.02% |
| 252 MiB, W=4 | 54% | 0.02% |
| 252 MiB, W=8 | 74% | 0.02% |
| 504 MiB, W=4 | 62% | 0.02% |

目标：恢复时间降低 ≥ 40%，存储膨胀 ≤ 20% —— 均达成（详见
`artifacts/bench_restore.json`）。基准含完整性闸门：恢复出的状态与原始状态
逐位比对，不一致则本次计时作废（退出码 1）。

运行：

```bash
.venv/bin/python benchmarks/bench_restore.py --mb 256 --workers 4 --runs 5
.venv/bin/python -m pytest tests/ -q
```

## 测试

`tests/` 覆盖：往返逐位一致、1/2/3/5/8 worker 重分片、分片不相交且完备、
合并、缺分片/篡改分片/篡改 manifest 均报错、存储膨胀 ≤20%、
torch 端到端（跨 worker 恢复后继续训练结果逐位一致）。
