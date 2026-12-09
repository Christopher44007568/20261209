# mptrainer

PyTorch 混合精度训练组件：梯度累积、截断批次处理、空批次安全、精确中断续跑。

## 特性

- **混合精度**：autocast（CUDA 默认 fp16，CPU 默认 bf16）+ FP32 主参数 /
  FP32 梯度累积 / FP32 损失归约，数值行为不向精度妥协。
- **梯度累积**：按窗口内**全局样本/ token 数**归一化（sum-then-divide），
  单步全量批次与 N 段微批次在数学上严格一致；样本长度差异极大时也不会
  产生 mean-of-means 偏差。
- **截断批次**：epoch 末尾不足一个累积窗口时调用 `flush()`，按实际累积
  数量归一化后照常更新。
- **空批次**：`count=0` 的微批次贡献严格为零（sum 归约，绝不产生 0/0）；
  全空窗口是确定性的无操作，记日志并计数，**绝不静默跳过**。
- **中断续跑**：检查点包含模型、优化器、GradScaler、窗口内部分梯度与
  全部 RNG 流（Python / PyTorch / NumPy / CUDA），恢复后继续训练与
  未中断运行逐位一致。
- **显式失败**：损失或梯度出现 NaN/Inf 时默认抛出 `NonFiniteLossError`
  （`strict=False` 时记错误日志、计数并跳过该次更新，同样不静默）。

## 快速开始

```python
import torch
from mptrainer import MixedPrecisionTrainer, sum_cross_entropy

model = MyModel().cuda()
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
trainer = MixedPrecisionTrainer(model, optimizer, accum_steps=4,
                                max_grad_norm=1.0)

for epoch in range(epochs):
    for x, y in loader:                       # x/y 可以是空批次
        stepped = trainer.micro_batch(
            lambda: sum_cross_entropy(model(x), y, ignore_index=-100)
        )
    trainer.flush()                           # 截断窗口照常更新
    print(trainer.metrics)
```

要点：

- 损失使用 **sum 归约**并返回 `(loss_sum, count)`；`count` 是参与损失的
  样本数或 token 数（变长序列用 token 数）。组件在窗口结束时用全局
  `count` 归一化梯度，因此单步与四段累积的参数/优化器状态偏差在
  FP32 下约 1e-7（验收阈值 1e-5）。
- `sum_cross_entropy` 在 FP32 中计算 log-sum-exp：logits 高达 ~1e4
  （fp16 softmax 早已溢出）时损失与梯度依然有限。
- 默认 `init_scale=256`：兼顾极大 logits（每个 logit 的梯度上界即
  scale 本身，256 远低于 fp16 上限 65504）与极小梯度（放大 256 倍后
  仍远在 fp16 下溢阈值之上）。

## 中断续跑

```python
from mptrainer import save_checkpoint, load_checkpoint

save_checkpoint(trainer, "ckpt.pt", extra={"epoch": epoch, "step": i})
# ... 之后（甚至是另一个进程）：
extra = load_checkpoint(trainer2, "ckpt.pt")   # 模型/优化器/scaler/RNG/窗口全部恢复
```

检查点可在**窗口中途**保存：已累积的部分梯度一并入档，恢复后继续累积，
结果与不中断完全一致（测试断言为 bitwise 相等）。

## 性能

`benchmarks/bench.py` 对比朴素 FP32 训练循环：

```bash
python benchmarks/bench.py --assert     # 吞吐 >= 1.3x FP32，峰值显存 <= 0.8x
```

吞吐来自 fp16 Tensor Core GEMM；显存节省来自 fp16 激活。稳态下可用
`check_loss_finite=False` 去掉每个微批次的一次设备同步（默认开启以
第一时间暴露 NaN）。组件不以跳过坏批次换取吞吐：任何异常都显式暴露。

## 测试

```bash
pip install -e ".[test]"
pytest tests/
```

- `test_equivalence.py`：单步 vs 四段累积（均匀 / 截断 / 变长 / 空批次 /
  梯度裁剪 / fp16 autocast[需 GPU]），比较损失、参数、优化器状态。
- `test_numerics.py`：极大 logits、极小梯度、NaN/Inf 严格与宽松模式。
- `test_resume.py`：窗口边界、窗口中途、带 dropout 的 RNG 续跑。
- `test_perf.py`：GPU 吞吐 / 显存验收（无 GPU 自动跳过）。

## 项目结构

```
mptrainer/
  trainer.py      # MixedPrecisionTrainer：autocast + 累积 + 归一化 + 步进
  losses.py       # FP32 sum 归约损失（空批次安全）
  checkpoint.py   # 训练状态 + RNG 持久化
  errors.py       # EmptyWindowError / NonFiniteLossError
tests/            # 验收测试套件
benchmarks/       # 吞吐与显存基准
examples/         # 端到端示例（含中断续跑）
```
