# Sparse Embedding Bag

零第三方运行时依赖的多 worker 稀疏嵌入袋训练层，用 Python 标准库的紧凑
`array`、开放寻址精确 ID 表和可插拔 worker 池实现。它面向重复 ID、哈希碰撞、
空袋、缺失特征和大小悬殊的分片，目标是与单机稠密参考保持相同的计数、梯度
和更新语义。

## 语义约定

- 特征 ID 使用有符号 64 位整数；`-1` 是默认缺失哨兵，Python 输入中的 `None`
  也会归一化为 `-1`。
- `offsets` 长度为 `bags + 1`，首项为 `0` 且非递减；相邻偏移相等表示空袋。
- 同一个 ID 在一个袋或多个袋中出现多次时，每次都独立贡献梯度和出现次数。
- `mode="sum"` 直接累加嵌入；提供 `weights` 时使用逐位置权重。
- `mode="mean"` 按有效位置数归一化；带权重时按有效权重之和归一化。缺失位置不
  进入分母，只有缺失特征的袋输出零向量。
- 哈希只负责分片路由和槽位探测。表项保存精确 ID，线性探测后仍逐字比较；两个
  不同 ID 即使哈希到同一槽也不会覆盖或串槽。
- 分片可以按任意顺序传入。结果按全局袋编号和分片名形成的规范顺序合并；worker
  完成顺序不影响输出、梯度、计数和参数。

## 目录

- `sparse_embedding_bag/hashing.py`：确定性 SplitMix64 与分片/槽位哈希。
- `sparse_embedding_bag/tables.py`：紧凑精确 ID 表、计数、参数和分片合并器。
- `sparse_embedding_bag/bags.py`：ragged offsets、缺失值、权重和均值系数。
- `sparse_embedding_bag/workers.py`：inline、thread、fork process 三种执行后端。
- `sparse_embedding_bag/layer.py`：多分片训练、确定性合并和 SGD 更新。
- `sparse_embedding_bag/reference.py`：同口径稠密 `vocab × dim` 参考实现。
- `tests/`：正确性、碰撞、乱序后端、多步训练、内存和可选 PyTorch 对照。
- `bench/benchmark.py`：稀疏多 worker 与普通稠密更新的吞吐/内存基准。

## 快速使用

```python
from sparse_embedding_bag import SparseEmbeddingBagLayer

layer = SparseEmbeddingBagLayer(
    dim=32,
    dtype="f",          # 也可使用 "d" 做 float64 对账
    num_workers=16,
    backend="process",  # 或 "thread" / "inline"
)

result = layer.train_batch(
    ids=[3, 3, -1, None, 7, 3],
    offsets=[0, 0, 4, 6],
    grad_output=[[0.0] * 32, [0.2] * 32, [0.3] * 32],
    lr=0.01,
    mode="mean",
    num_shards=64,
    return_gradients=True,
)

result.outputs                 # 长度 bags * dim 的扁平 float64 输出
result.count_for_id(3)         # 精确出现次数
result.gradient_for_id(3)     # 长度 dim 的合并梯度
result.parameter_for_id(3)     # SGD 更新后的参数行
```

显式传入大小悬殊的分片时使用 `BagShard`：

```python
from sparse_embedding_bag import BagShard

shard = BagShard(
    ids=[...],
    offsets=[0, 12, 40],
    grad_output=flat_grad,      # 长度 bags * dim
    dim=32,
    bag_indices=[10, 11],      # 这些袋在全局批次中的位置
    mode="sum",
    name="large-skew-shard",
)
layer.train_shards([tiny_shard, huge_shard, empty_shard], lr=0.01)
```

## 验证

只使用标准库运行完整测试：

```bash
python3 -m unittest discover -s tests -v
```

安装了 `pytest` 和 `torch` 时，可选测试会把前向和梯度与
`torch.nn.EmbeddingBag(mode="mean")` 及 autograd 逐项比较：

```bash
python3 -m pytest -q
```

运行基准并写入 JSON：

```bash
python3 bench/benchmark.py
```

当前机器上的一次默认参数结果保存在 `artifacts/benchmark-result.json`：

- 工作负载：8000 个袋、136718 个有效位置、3000 个唯一 ID、64 个逻辑分片、16
  个进程 worker。
- 稀疏层：约 `0.386 s/step`，约 `20707 bags/s`。
- 稠密标量参考：约 `1.452 s/step`，约 `5510 bags/s`。
- 实测加速比：`3.76x`，脚本硬门槛为 `2.0x`。
- 紧凑表字节数 / 有效嵌入参数字节数：`1.171`，低于 `1.4` 上限。

同一脚本在负载较低时的探参结果约为 `2.19x`；数值会随共享主机负载波动，但默认
配置保留了超过门槛的余量。内存比值口径是稀疏表自身的紧凑存储（参数、精确 ID、
计数和开放寻址槽位）；基准 JSON 另外记录父进程和 worker 的最大 RSS。

测试覆盖包括：

- 重复 ID、跨袋重复、空袋、`-1`/`None` 缺失和权重均值。
- 强制所有哈希槽相同的碰撞链，断言两个碰撞 ID 的梯度没有丢失或串槽。
- 分片正序、逆序和随机换序，以及 inline/thread/process 后端逐值一致。
- 三步随机训练后，累计计数、梯度和 float64/float32 参数与稠密参考一致；
  float32 参数相对误差断言小于 `1e-6`。
- 16 维 float32、12000 个 ID 的紧凑表开销断言不超过 `1.4`。
- 可选 PyTorch `EmbeddingBag` 前向/反向对照通过。

## 依赖与可复现性

运行时不需要 NumPy、PyTorch 或编译器，Python 3.10+ 即可。测试和基准均使用固定
随机种子；`bench/benchmark.py --output <path>` 会输出完整参数、工作负载统计、
计时和内存报告。

Repository initialized for 20261209.
