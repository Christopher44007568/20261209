# 20261209

## seqcollate — 变长序列整理模块

数据侧交付的变长序列整理（collate）模块：输入多字段样本列表，输出对齐后的
批次张量以及 `attention_mask`、`position_ids`、`loss_mask`。

### 用法

```python
from seqcollate import collate_batch

samples = [
    {"input_ids": [10, 11, 12], "labels": [10, -100, 12], "token_type_ids": [0, 0, 0]},
    {"input_ids": [20],           "labels": [20],            "token_type_ids": [0]},
    {"input_ids": [],             "labels": [],              "token_type_ids": []},
]
batch = collate_batch(samples)
# batch["input_ids"]      (3, 3) int64，右侧 padding
# batch["attention_mask"] (3, 3) 真实 token 为 1，padding 为 0
# batch["position_ids"]   (3, 3) 每个样本内从 0 重新编号，padding 为 0
# batch["loss_mask"]      (3, 3) labels != -100 且非 padding 的位置为 1
```

参数：`fields`（整理哪些字段）、`pad_values`（逐字段 padding 值）、
`label_field` / `ignore_index`（损失掩码语义）、`padding_side`、`device`。

### 正确性不变量

- 真实位置的结果只依赖真实 token；padding 位置永远是配置的 padding 值，
  padding 内容不会影响任何结果。
- 空样本（长度 0）产生全 padding 行与全 0 掩码，且不影响批内其他样本。
- 每一行都是对应样本的纯函数：批内混合任意长度不改变任何单样本结果。

### 性能设计

- 全字段共享一次扁平化索引计算，逐字段一次 `np.fromiter` 展平 +
  一次稀疏 scatter，无任何 Python 逐 token 循环。
- 掩码不由广播算术生成，而是向归零缓冲区稀疏写入真实位置，
  padding 位置天然为 0。
- 所有输出共用一块融合存储（单次分配；CPU 上由 `np.zeros` 提供惰性零页），
  因此各输出张量是同一存储上的视图——请勿对其做 `resize_` 等重分配操作。

### 测试与基准

```bash
python3 -m unittest discover -s tests -v     # 12 个正确性/不变量测试
python3 benchmarks/benchmark.py              # 写入 artifacts/benchmark.json
```

基准场景：batch 256、长度 ∈ {0,1,8,32,128,512,1024,2048}、右 padding、
2 个 torch 线程。验收标准：吞吐相对 `pad_sequence` 参考实现提升 ≥ 50%，
估算峰值张量显存 ≤ 256 MiB 预算。当前结果见 `artifacts/benchmark.json`
（吞吐提升约 1.6–1.9x，对 naive 循环基线约 60x，峰值约 33 MB）。

依赖：`torch`（CPU 即可）、`numpy`。
