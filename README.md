# 在线线性回归统计组件

零第三方依赖（仅 Python 标准库）的在线最小二乘组件，持续接收乱序特征与
延迟标签，核心状态大小只与特征维度有关、不随样本数量增长。

## 需求对照

| 需求 | 实现方式 |
| --- | --- |
| 乱序特征 / 延迟标签 | 以 `sample_id` 双侧缓冲（`observe_features` / `observe_label`），两半到齐后立即合并并释放缓冲 |
| 中断恢复误差 ≤ 1e-8 | 全部充分统计量使用 Neumaier 补偿累加；状态 JSON 原子落盘（`tempfile` + `os.replace` + `fsync`），恢复后继续累加 |
| 强相关不出非数 | 循环 Jacobi 正交特征分解 + SVD 风格 `rcond` 截断的伪逆解，重复列/近奇异矩阵返回有限最小范数解 |
| 尺度变化不翻转 | 求解前对 Gram 矩阵做对角归一化到相关矩阵，列尺度 1e-9~1e9 混合也不被单列主导；非有限输入直接拒绝 |
| 吞吐 ≥ 基线 1.5 倍 | 在线更新只维护 O(d²) 固定统计量，求解延迟到取系数时；基准对照“每条样本全量重拟合”的朴素基线 |
| 状态不随样本增长 | 常驻状态为 Gram 矩阵 O(d²)、交叉项与列和 O(d)；仅未配对行临时缓冲，配对即释放 |

## 快速使用

```python
from online_lr import OnlineLinearRegression, batch_linear_regression

model = OnlineLinearRegression(dimension=4)

# 特征先到、标签后到（顺序任意，sample_id 负责配对）
model.observe_features("row-1", [1.0, 2.0, None, 4.0])
model.observe_label("row-1", 5.0)

# 标签先到、特征后到
model.observe_label("row-2", 3.0)
model.observe_features("row-2", {0: 1.5, 2: 2.5})  # 稀疏映射，缺列按 0

# 完整行便捷接口
model.update("row-3", [1.0, 2.0, 3.0, 4.0], 6.0)

coefficients, intercept = model.coefficients()
prediction = model.predict([1.0, 2.0, 3.0, 4.0])

# 中断恢复
model.save("state.json")
restored = OnlineLinearRegression.load("state.json")

# 一次性批处理参考（同一数值约定）
batch_coefficients, batch_intercept = batch_linear_regression(rows, dimension=4)
```

## 数据契约

- 缺失特征支持两种写法：稠密序列中的 `None`，或稀疏映射 `{列下标: 值}`。
  两者都采用**掩码零约定**——缺失位置对充分统计量贡献 0。批处理参考
  `batch_linear_regression` 使用完全相同的约定，因此在线与批处理可以在
  1e-8 内严格对齐；若后续需要均值插补，应同时替换两侧实现以保持同一参照。
- 非有限输入（`NaN` / `±inf`，包括标签）在进入统计量前抛出 `ValueError`，
  保证任何路径都不会产出非数。
- 重复投递同一 `sample_id` 的特征或标签抛出 `ValueError`，防止静默双算。
- 截距为隐式截距，通过中心化求解，无需在输入里手工补常数列。
- 尚无完整样本时 `coefficients()` 返回全零系数与零截距（有限值），
  而不是未定义结果。

## 数值设计

1. **补偿累加**：每个标量统计量保存 `total + correction` 两个浮点，抑制
   长流中大数吃小数的精度损失。
2. **中心化正规方程**：在线维护 `X'X`、`X'y`、列和、标签和与样本数，
   求解时减去外积得到中心化 Gram 矩阵，等价于带截距 OLS。
3. **对角归一化**：用 Gram 对角线把矩阵缩放到相关矩阵（元素落在
   `[-1, 1]`），零方差列安全跳过，避免除零和尺度翻转。
4. **Jacobi 特征分解 + 伪逆**：纯正交旋转，特征值低于
   `rcond * 最大特征值`（默认 `rcond = d * eps`，与 `numpy.linalg.lstsq`
   默认口径一致）的方向被截断，强相关/重复列得到有限最小范数解。
5. **求解只在取系数时发生**：更新路径保持 O(d²) 固定开销，允许用更重的
   稳定求解换取数值安全；精度门限未通过时基准直接失败，不计速度成绩。

## 状态与中断恢复

- `save(path)` 先写同目录临时文件，`fsync` 后 `os.replace` 原子替换，
  中断不会留下半截状态文件。
- 快照包含全部补偿累加器以及尚未配对的 `pending_features` /
  `pending_labels`，恢复后迟到的另一半仍可正常配对。
- 核心状态结构为 `d×d` Gram + O(d) 向量，与样本数无关；`count` 是唯一
  随样本数变化的标量。

## 验证

```bash
python3 -m unittest discover -s tests -v   # 11 项需求级测试
python3 benchmark.py                       # 吞吐与精度联合门限
```

当前环境实测（纯标准库、CPython，d=8、220 条样本）：

- 在线更新对朴素全量重拟合加速约 **128x**（门限 1.5x）。
- 与一次性批处理的最大相对误差为 **0**（门限 1e-8）。
- 强相关（相关系数 0.999999、精确重复列）、1e-9~1e9 混合尺度、缺失特征、
  序列化恢复等场景均无 `NaN`/`inf`，系数符号与批处理一致。

## 目录结构

```
online_lr/
  accumulate.py   # Neumaier 补偿累加
  solver.py       # Jacobi 特征分解、相关矩阵归一化、伪逆求解
  batch.py        # 一次性批处理参考与朴素重拟合基线
  model.py        # 在线模型、乱序缓冲、状态序列化
tests/            # unittest 需求级测试
benchmark.py      # 吞吐基线与精度联合门限
```
