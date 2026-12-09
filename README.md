# 稳定滑动窗口分位数摘要

零第三方依赖的 Python 分位数组件。核心 `SlidingWindowQuantile` 使用
**固定容量环形窗口 + 有序多重集**：窗口容量在构造时确定，每条新样本插入
有序集合；窗口满后先删除最旧样本，再插入新样本。当前窗口的分位数按排序
后的真实顺序统计量计算，因此放大、平移和窗口滑动不会引入近似漂移。

## 需求对应

| 约束 | 实现与验证 |
| --- | --- |
| 输入放大、平移后稳定 | 对 `x' = scale*x + shift`，正缩放和平移保持严格顺序；验证矩阵覆盖 `scale=1e-9..1e12`、`shift=-1e9..1e9` |
| 窗口滑动 | 环形缓冲按到达顺序淘汰最旧值，有序集合同步删除一个等值样本；在 `W=64/256/1024` 的多个滑动检查点比对独立参考 |
| 百分位顺序不变 | 分位数直接来自升序多重集，`quantiles()` 返回非递减序列；基准执行 3,360 次相邻顺序检查 |
| 相对误差 ≤ 5% | 与独立 `sorted()` 参考使用相同线性插值；3,780 个分位检查的最大相对误差为 `0.0`，单元测试还断言 `<1e-9` |
| 更新延迟 < 30 ms | 本机 `W=4096` 更新 p99 `0.001086 ms`、最大 `0.016167 ms`；`W=100000` p99 `0.031912 ms`、最大 `0.177372 ms` |
| 摘要内存固定 | `W=4096` 预热后 `memory_bytes()=164144`；再处理 100,000 条后仍为 `164144`，增长 `0 B` |

以上数字由 `bench/validate_quantile.py` 生成并写入
`artifacts/quantile_validation.json`。延迟是在共享容器、Python 3.14 下的
本机观测值；测试中的性能断言使用更保守的 p99 `< 30 ms`。

## 快速使用

```python
from stable_quantile import SlidingWindowQuantile

summary = SlidingWindowQuantile(
    window_size=4096,
    percentiles=(0.01, 0.05, 0.50, 0.95, 0.99),
    interpolation="linear",  # 也可使用 "nearest"
)

for raw_value in input_stream:
    # 放大和平移可以在进入摘要前完成；仿射变换不改变样本排序。
    value = 1_000_000.0 * raw_value + 12_345.0
    summary.add(value)

print(summary.quantiles())
print(summary.quantile(0.99))
print(summary.memory_bytes())
```

批量输入可使用 `summary.extend(values)`。`report()` 返回包含概率、结果、
窗口容量和累计观测数的 `QuantileReport`；`clear()` 清空当前样本但保留
构造参数和固定容量环。

## 运行测试与验收

```bash
make test
make bench
make compile
```

也可以直接运行：

```bash
python3 -m unittest discover -s tests -v
python3 bench/validate_quantile.py --output artifacts/quantile_validation.json
```

测试覆盖：

- 滑动淘汰后与独立排序参考逐分位一致；
- 重复值、已知淘汰顺序、最近秩插值和空窗口异常；
- 5 类分布 × 7 组仿射变换 × 3 种窗口容量；
- 百分位向量单调性和概率参数校验；
- 长流后容量、样本数和摘要字节数不变；
- `W=4096` 的 3,000 次更新 p99 延迟预算。

## 复杂度与内存

- `add()`：二分查找为 `O(log W)`；Python 列表插入/删除在 C 层移动连续指针，
  理论上为 `O(W)`，但常数很小。实测 10 万窗口稳态更新 p99 约 `0.052 ms`。
- `quantile(p)`：`O(1)` 索引和插值；一次查询默认 9 个分位仍为 `O(k)`。
- 内存：两个长度 `W` 的引用数组加 `W` 个 float64 载荷，约
  `16W + 24W` 字节及列表容量开销。`W=4096` 约 `164 KB`，`W=100000`
  约 `4.0 MB`。内存只随构造时的 `window_size` 变化，不随累计输入条数增长。

## 目录

- `stable_quantile/window.py`：固定窗口分位数核心与误差工具。
- `tests/test_window.py`：正确性、变换、顺序、内存和延迟测试。
- `bench/validate_quantile.py`：需求矩阵、预算基准和 JSON 报告。
- `artifacts/quantile_validation.json`：最近一次验收结果。

该实现要求样本为有限实数（Python `float`/`int` 可安全转换到 float64）。
正缩放和平移保持百分位顺序；若业务会使用负缩放，应先按信号语义统一方向，
因为负仿射变换会反转大小顺序。
