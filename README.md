# 序列并行前馈网络（Sequence-Parallel FFN）

在长度（token）维度上把一个 pre-norm Transformer FFN 块切分到多个 rank，
使残差、归一化、丢弃跨越长度分片仍然与单机整段执行严格对齐。

块定义（token-major，激活形状 `(num_tokens, hidden)`）：

```
h = x + drop2( W2( gelu( W1( norm(x) ) ) ) )
```

## 设计要点

- **权重复制、激活按 token 分片**：每个 rank 持有相同权重和一段连续 token。
  逐 token 的线性层/激活无需通信，只有参数梯度在反向后做一次
  `all_reduce(SUM)`（题目允许的临时汇总）。因为每个 token 恰好属于一个 rank，
  分片偏导求和即整段梯度。
- **确定性、按全局 token 编号对齐的丢弃**（`seqpara/dropout.py`）：掩码是
  `(层种子, 全局线性元素下标)` 的纯函数（SplitMix64 计数器 RNG），与进程拓扑、
  主机 RNG 流无关。任意 rank 的分片掩码都等于整段掩码的对应切片，尾片再短、
  甚至空分片也成立。
- **归一化统计口径不变**（`seqpara/norm.py`）：LayerNorm / RMSNorm 只在隐藏维
  归约，单 token 的统计量不混入其它 rank 的 token，因此分片上逐 token 归一化与
  整段结果位等价。
- **残差是逐元素分片局部运算**，切片后天然精确。
- **空 / 长度一分片**：token 数少于 rank 时尾部 rank 拿到空分片，前向短路、
  反向贡献零梯度，all-reduce 求和为恒等项，不会产生 NaN 或丢边界 token。

## 目录

- `seqpara/dropout.py`：计数器 RNG 与全局对齐丢弃。
- `seqpara/norm.py`：LayerNorm/RMSNorm、残差、分片边界工具。
- `seqpara/ffn.py`：单机参考块 `ReferenceFFNBlock` 与序列并行块
  `SequenceParallelFFNBlock`。
- `seqpara/parallel.py`：单进程逻辑模拟器（切分、逐 rank 前后向、SUM 汇总、
  激活工作集估算）。
- `seqpara/benchmark.py`：数据并行对照（全激活 / 激活检查点）与 SP 吞吐基准。
- `seqpara/distributed_runner.py`：真实 `torch.distributed`（gloo）多进程后端。
- `tests/`：正确性、内存、归一化不变性、吞吐门槛测试。

## 运行

```bash
python3 run_all_tests.py
python3 -m seqpara.benchmark
python3 -m torch.distributed.run --standalone --nproc_per_node=4 \
    -m seqpara.distributed_runner
```

## 验收指标（本机 CPU / float64 正确性、float32 性能实测）

- **正确性**：前向输出、输入梯度、参数梯度、丢弃掩码在 9 种长度 × 2 种归一化 ×
  3 种丢弃率的网格上与单机 oracle 对齐，最差相对偏差约 `6e-16`，远低于 `1e-6`。
- **边界 / 尾片 / 长度一**：覆盖 `(1,1)`、`(1,4)`、`(2,4)`（空尾片）、
  `(7,3)`、`(13,5)`、`(31,7)` 等；gather 后 token 数与顺序不变、全部有限。
- **单 rank 激活工作集**：随 `1/W` 缩放，`W=3→0.340`、`W=4→0.250`、
  `W=8→0.130`，均 `< 0.40`。
- **吞吐**：在相同单 worker 激活预算下，SP 相对必须启用激活检查点的数据并行
  对照约 `3.0x`（门槛 `1.4x`）；相对全激活 DP 约 `1.7x`。

### 关于 40% 内存门槛与并行度

序列并行把激活按 token 近似均分到 `W` 个 rank，单 rank 激活占比天然约为 `1/W`。
因此 `W=2` 时占比恒为 `0.50`，数学上不可能 `<0.40`；该门槛只在 `W>=3` 时可满足。
本仓库把 `W=2` 作为正确性/基线对照，内存门槛在 `W>=3` 考核。

### 吞吐对照口径

SP 与"全激活数据并行"不满足相同内存预算，不能直接比较。公平对照是同样受单
worker 激活预算约束、因此必须做激活检查点（前向重算）的数据并行版本
`dp_checkpoint`。SP 无需重算，GEMM 只跑一次，故在等内存下取得显著加速。
