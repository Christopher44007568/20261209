# Elastic Distributed Sampler

支持 worker 数动态变化与中断续跑的分布式采样器，保证 **100% 覆盖率与顺序复现**，
准备时间 **远低于 150 ms**（实测见下）。

## 设计

- **全局顺序与 worker 数解耦**：每个 epoch 的样本顺序是 `(seed, epoch, dataset_size)`
  的纯函数——用 Feistel 网络 + cycle-walking 在 `[0, N)` 上构造确定性置换
  （`FeistelPermutation`）。逐索引 O(1) 惰性计算，不物化排列，准备时间与数据集
  大小无关。
- **定长 chunk 静态分配**：置换后的全局流切成 `chunk_size` 的 chunk，chunk `c`
  分配给 worker `c % W`。扩缩容只重新分配*剩余* chunk，epoch 的样本集合不变。
- **精确续跑**：checkpoint 按段记录 `(num_workers, 各 rank 已消费前缀计数)`
  （`SamplerCheckpoint`），每次扩缩容追加一段，可精确还原已消费集合。恢复时
  用 CRT 跳转定位每个新 rank 的首个未消费 chunk（复杂度 O(旧 worker 数)，
  与数据集大小无关），迭代中逐 chunk 跳过已消费项——任意扩缩容历史下
  不重、不漏。
- **一致性优先**：为满足"样本集合不得改变"，恢复路径宁可多做 O(段数) 次
  成员判断，也不采用可能改变集合的近似重分区。

## 用法

```python
from elastic_sampler import ElasticDistributedSampler, SamplerCheckpoint

sampler = ElasticDistributedSampler(dataset_size=10_000_000, seed=0, chunk_size=256)

# 正常迭代（rank 视角）
for index in sampler.iter_indices(epoch=0, num_workers=8, rank=0):
    ...

# 中断：worker 上报各自序列中已处理的位置数（含被旧 checkpoint 覆盖而跳过的）
ckpt = SamplerCheckpoint.record(epoch=0, num_workers=8, consumed_per_rank=counts)
saved = ckpt.to_dict()                      # 可 JSON 序列化

# 续跑：worker 数可以从 8 变为任意值，样本集合与全局顺序不变
ckpt = SamplerCheckpoint.from_dict(saved)
for index in sampler.iter_indices(epoch=0, num_workers=16, rank=0, checkpoint=ckpt):
    ...
```

## 实测（Python 3.14，chunk_size=256）

| 数据集规模 | 冷启动 | epoch 切换 | 续跑+扩容（4→16，90% 已消费） |
|---|---|---|---|
| 1,000,000 | 0.48 ms | 0.43 ms | 7.0 ms |
| 10,000,000 | 0.71 ms | 0.61 ms | 10.9 ms |
| 100,000,000 | 1.06 ms | 1.06 ms | 17.6 ms |

均远低于 150 ms 预算。索引生成约 0.36M 个/秒（纯 Python 单线程，惰性产生）；
如需更高吞吐可批量取 chunk 或用 NumPy 向量化 `map`。

## 测试

```bash
python3 -m unittest test_elastic_sampler -v
```

16 个测试覆盖：置换双射性、100% 覆盖率与无重复、顺序 100% 复现、
同/异 worker 数续跑与不间断运行完全一致、链式扩缩容 checkpoint 合并、
序列化往返、200 组随机扩缩容历史模糊测试、四类准备时间 < 150 ms。
