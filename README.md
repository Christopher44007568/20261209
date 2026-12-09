# gradnorm

纯标准库实现的流式梯度范数统计。它把梯度元素平方后累加，再在窗口
关闭时开平方，因此天然支持任意分片与非重叠窗口的合并。

## 契约

| 指标 | 实现与验收 |
| --- | --- |
| 跨窗口/分片相对误差 | `<= 1e-8`，内部使用 50 位十进制精度 |
| 重置后残留 | 当前窗口、历史、总计和计数全部精确归零 |
| 窗口推进时延 | P99 及本机最大延迟均 `< 5 ms` |
| 状态内存 | 与元素数、分片数无关；序列化状态远低于 `64 KB` |

关键设计：

- 每个浮点数都通过 `Decimal.from_float` 保留原始二进制值后再平方，
  避免普通 `float` 累加的顺序漂移。
- 状态只保存“平方和 + 两个计数”，不保存梯度元素或分片身份。
- 窗口关闭是常数时间操作：取平方和、开方、并入总计、重置当前标量。
- 分片既可以各自使用累加器后合并，也可以直接向同一窗口提交预计算
  的平方和。

## 安装与使用

项目无需第三方依赖，可直接从仓库导入：

```python
import math

from gradnorm import GradientNormAccumulator, StreamingGradientNorm

# 单分片：3^2 + 4^2 = 25
acc = GradientNormAccumulator()
acc.add_gradient([3.0, 4.0])
assert acc.norm == 5.0

# 多分片：每个 rank 计算局部分量，再合并为全局范数
rank0 = GradientNormAccumulator()
rank1 = GradientNormAccumulator()
rank0.add_gradient([1.0, 2.0])
rank1.add_gradient([2.0])
rank0.merge(rank1)
assert math.isclose(rank0.norm, math.sqrt(9.0))

# 任意边界窗口：由调用方决定何时推进
stream = StreamingGradientNorm()
stream.update([1.0, 2.0], shard="rank-0")
stream.update([2.0], shard="rank-1")
window = stream.advance_window()
assert window.norm == 3.0
assert stream.total_norm == 3.0

# 重置不保留任何补偿项或历史残差
stream.reset()
assert stream.current_norm == stream.last_norm == stream.total_norm == 0.0
```

### 自动窗口

`StreamingGradientNorm(window_size=n)` 会在第 `n` 次 `update` 调用后自动
推进，并返回该窗口的结果。自动模式适合单分片；多分片建议使用
`window_size=None`，等所有分片提交完同一窗口后显式调用
`advance_window()`，避免某一个分片提前结束窗口。

### 状态传输

`state_dict()` / `from_state()` 用于检查点或跨进程转移，
`state_bytes()` 返回紧凑 JSON 编码后的字节数。状态包含版本号和窗口边界，
不包含分片列表。

```python
snapshot = stream.state_dict()
restored = StreamingGradientNorm.from_state(snapshot)
assert restored.state_bytes() <= 64 * 1024
```

如果多个 rank 各自维护相同的窗口边界，也可以直接合并整个流式状态：

```python
global_state = StreamingGradientNorm.combine([rank0_stream, rank1_stream])
```

## 验证

```bash
python3 -m unittest discover -s tests -v
python3 -m gradnorm
```

验收入口会使用 6 万个元素、16 个分片和 10 个非均匀窗口，检查精度、
分片合并、重置残留、1000 次窗口推进延迟以及序列化状态大小，并逐项输出
`PASS` / `FAIL`。
