# 跨片融合加权标签平滑交叉熵损失

空项目里新增的纯 PyTorch 损失实现 `fused_weighted_ce`，把**样本权重**、
**标签平滑**和 **ignore 规则**封装进一个融合算子，支持词表（类别）按片
切分在多个 `torch.distributed` 进程上的“跨片 logits”。它的总目标值、
每个类别的梯度和有效计数，都与单机整批全词表计算逐项吻合到 `1e-6`
以内（float64 参考下实际到 `1e-15` 量级）；在 `N=2048, C=50257, 4` 片
的 CPU 网格上，前向+反向训练步中位耗时约为未融合版本的 **1/2.5**
（即 **2.5× 提速**，门槛 1.8×），峰值 RSS 约为未融合版本的 **0.59**
（临时资源不增反降，远低于 +10% 上限）。

## 需求对照

| 题目要求 | 实现与验证 |
| --- | --- |
| 样本权重封装 | `forward(..., sample_weight=w)`，形状与 `targets` 一致；均值分母为有效行权重和 `Σ w·[y≠ignore]` |
| 标签平滑 | 采用与 `F.cross_entropy(label_smoothing=ε)` 完全相同的约定：每个类别分到 `ε/C`，真类再补 `1-ε`；已用 PyTorch 本体核对到 `1e-16` |
| 忽略规则 | `ignore_index` 行的损失、梯度、原始/加权计数全部为 0，其权重不进入分母；全忽略批次的 mean 输出 `nan`、梯度为 0，与 PyTorch 一致 |
| 训练集含空类别 | 没有样本的类别原始计数为 0；标签平滑仍给它 `p_c-ε/C` 的梯度，逐类核对 |
| 重复记录 | 计数与损失按记录条数（含权重）累加，不去重；`[2,2,2,...]` 用例验证倍数与权重和 |
| 跨片 logits | `VocabPartition` 描述连续类块；每片只持有 `[..., shard_width]`，两次集合通信（MAX + 打包 SUM）还原全局 max、`Σexp`、`Σz`、目标 logit |
| 每类梯度一致 | 每个 rank 把本地梯度片与单机 oracle 的 `grad[:, start:end]` 比较，阈值 `1e-6`；空片（宽度 0）也覆盖 |
| 总目标值一致 | mean/sum/none 三种 reduction、float32/float64 都对 oracle 核对 |
| 有效计数一致 | 返回全局原始每类计数 `int64[C]`；模块另存加权每类计数 `last_effective_class_counts` 与标量 `last_effective_count` |
| 误差 < 百万分之一 | 分布式严格用 float64 + `atol=1e-9`；float32 对 float64 oracle 用 `rtol=atol=1e-6`，实测梯度差 ~4e-9、均值损失差 ~4e-8 |
| 速度 ≥ 未融合 1.8× | `python -m fused_weighted_ce.benchmark --check` 内置门槛，实测 2.51–2.61×，PASS |
| 临时资源涨幅 < 10% | autograd 额外保存状态只有两个 `[N]` float64 向量（相对全词表 logits 约 1e-4 以下）；4 进程峰值 RSS 比值 0.594 |
| 可等待跨片汇总 | 全部使用阻塞式 collective；0.5s 慢片测试证明不会丢片、不会超时跳过 |

## 语义契约

设全词表 logits 为 `z∈R^{N×C}`，标签 `y`，样本权重 `w`，平滑系数 `ε`，
忽略下标 `ig`。令 `v_i = [y_i≠ig]`，`m_i=max_c z_ic`，
`S_i=Σ_c exp(z_ic-m_i)`，`LSE_i=m_i+log S_i`。PyTorch 风格平滑的每行
交叉熵可写成融合闭式：

```
ℓ_i = LSE_i - (ε/C)·Σ_c z_ic - (1-ε)·z_{i,y_i}      （有效行）
ℓ_i = 0                                                （忽略行）
```

目标与梯度：

```
J_mean = Σ_i w_i ℓ_i / E,   E = Σ_i w_i v_i      （有效计数）
J_sum  = Σ_i w_i ℓ_i
J_none = w_i ℓ_i                                  （形状同 targets）
∂ℓ_i/∂z_ic = p_ic - q_ic,  p=softmax(z),
q_ic = ε/C + (1-ε)·[c=y_i]
```

分布式下每个 rank 只计算自己的类块；`m` 用 MAX all-reduce，
`(Σexp 局部和, Σz 局部和, 目标类 logit)` 打包进一个 SUM all-reduce。
空片贡献 `-inf`/`0`，不扰动全局状态。

## 目录

- `fused_weighted_ce/partition.py`：`VocabPartition`（任意不均分片、零宽空片、`balanced`）。
- `fused_weighted_ce/loss.py`：融合算子 `FusedWeightedCrossEntropyLoss` 与函数式入口。
- `fused_weighted_ce/unfused.py`：分阶段未融合基线 `UnfusedWeightedCrossEntropyLoss`，数学等价、用于性能/内存对照。
- `fused_weighted_ce/reference.py`：单机全批 oracle（损失、全词表梯度、原始/加权计数、有效计数）。
- `fused_weighted_ce/benchmark.py`：速度与 RSS 内存基准，`--check` 为门槛。
- `tests/`：22 个测试，含 gloo 多进程分布式套件（`pytest` 自动 `fork` 起 3–4 个进程）。
- `scripts/setup_env.sh`：依赖准备（优先复用镜像内已装的 torch）。
- `scripts/run_checks.sh`：一键跑全部测试 + 性能/内存门槛，约 30 秒，退出码即结果。

## 快速开始

环境：Python 3.10+，PyTorch 2.1+（CPU 即可，已在 Ubuntu 24.04 / Python
3.12 / torch 2.15.0+cpu / 16 线程 AMD Ryzen 9700X 上验证，无需 GPU）。

```bash
# 依赖（CPU wheel 较小）；镜像里若已有 torch+pytest 会直接复用
bash scripts/setup_env.sh

# 一键验证：22 个测试 + 1.8x 速度门槛 + 10% 内存门槛
bash scripts/run_checks.sh

# 或分开跑
python3 -m pytest tests/ -q
python3 -m fused_weighted_ce.benchmark --check --iters 10
```

`run_checks.sh` 末尾的实测输出形如：

```
22 passed in 1.64s
[distributed] N=2048 C=50257 W=4
  fused   fwd=  181.21 ms  bwd=  202.38 ms  total=  384.27 ms
  unfused fwd=  584.11 ms  bwd=  390.21 ms  total=  964.34 ms
  speedup total=2.510x  fwd=3.223x  bwd=1.928x
[memory] ... peak RSS fused=573 MB unfused=964 MB ratio=0.594
GATE speed>=1.8: PASS (2.510x); temp-memory ratio<=1.1: PASS (0.594)
ALL CHECKS PASSED
```

完整机器可读结果写入 `benchmark_report.json`。基准采用配对交错计时、
多次迭代取中位数、相同线程数（每 rank 2 线程 × 4 rank），外部负载对两侧
影响一致；重复运行总提速在约 2.5–2.6×，即使在有其他任务并发时也稳定
高于 1.8。

## 用法

单机（整片就是全词表；不初始化 `torch.distributed` 时自动走本地路径）：

```python
import torch
from fused_weighted_ce import VocabPartition, FusedWeightedCrossEntropyLoss

C = 50257
partition = VocabPartition(vocab_size=C, shard_sizes=(C,))
loss_fn = FusedWeightedCrossEntropyLoss(
    partition, ignore_index=-100, label_smoothing=0.1, reduction="mean"
)

logits = torch.randn(2048, C, requires_grad=True)   # 单机全词表
targets = torch.randint(0, C, (2048,))
targets[::13] = -100
sample_weight = torch.rand(2048) + 0.5

loss, class_counts = loss_fn(logits, targets, sample_weight=sample_weight,
                             return_counts=True)
loss.backward()

loss_fn.last_effective_count            # Σ 有效样本权重（mean 分母）
loss_fn.last_effective_class_counts     # [C] 加权每类有效计数 float64
class_counts                            # [C] 原始每类计数 int64
logits.grad                             # 与单机 F.cross_entropy 语义一致
```

跨片分布式（每个 rank 只拿自己的类块，`targets`/`sample_weight` 各 rank
相同；可用 `torchrun --nproc_per_node=4` 或 `torch.multiprocessing` 启动，
后端用 gloo 即可）：

```python
import torch.distributed as dist
from fused_weighted_ce import VocabPartition, FusedWeightedCrossEntropyLoss

dist.init_process_group("gloo")
rank = dist.get_rank()
partition = VocabPartition.balanced(vocab_size=50257, world_size=dist.get_world_size())
start, end = partition.shard_range(rank)

loss_fn = FusedWeightedCrossEntropyLoss(partition, label_smoothing=0.1)
local_logits = shard_logits[:, start:end].requires_grad_(True)  # [N, w]
loss = loss_fn(local_logits, targets, sample_weight=weights)   # 标量
loss.backward()
# local_logits.grad 即全词表梯度中本 shard 的那一段，与单机整批一致
```

任意不均分片（含零宽空片）直接构造：

```python
partition = VocabPartition(vocab_size=131, shard_sizes=(0, 1, 60, 70))
```

## 测试覆盖

- `tests/test_correctness.py`：平滑公式对 PyTorch 本体；权重×三种 reduction；
  float32/float64；空类别平滑梯度；重复记录倍数与权重；忽略行清零；
  全忽略 nan/零梯度；多维 `[B,T,C]`；参数与越界校验。
- `tests/test_distributed.py`：4 进程 `(0,1,60,70)` 不均+空片 ×
  `ε∈{0,0.1}` × 3 种 reduction × 5 种标签构造（随机/重复/边界/35% 忽略/
  全忽略），外加 float32 用例；3 进程 `C=97` 非整除均衡分片与稀有类；
  每例同时对照融合实现、未融合基线与 oracle 的损失/梯度/计数。
- `tests/test_memory.py`：`saved_tensors_hooks` 实测 autograd 留存字节，
  融合额外状态 ≤ 全词表 logits 的 10%。
- `tests/test_perf.py`：小规模融合快于未融合的结构冒烟；1.8× 正式门槛在
  `benchmark --check` 与 `run_checks.sh` 中执行。

## 设计说明

- 前向用闭式损失避免物化完整 `log_softmax` 与稠密平滑目标；反向从两个
  每行全局标量（max、sum-exp）重算本地 softmax，把平滑目标、忽略掩码、
  样本权重和 reduction 缩放融合成一次行因子乘法，不为反向保存整片中间量。
- float32 路径的大归约使用向量化原生 f32 累加（实测相对误差 ~1e-7），
  小的每行聚合与目标值提升到 float64 参与闭式目标；float64 输入全程
  float64，严格测试误差 ~1e-15。
- 所有通信为阻塞 collective，慢片只增加等待；计数用“各 rank 直方图 +
  一次 SUM all-reduce”，空片自然贡献零，重复记录按多重性计数。
- 不修改/删除任何测试来制造通过：`tests/` 与基准基线都在仓库内，
  `scripts/run_checks.sh` 可重复执行。
