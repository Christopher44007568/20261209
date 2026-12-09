# shardclip

跨分片梯度裁剪：用一次标量 all-reduce 得到精确的全局 L2 范数，再让每个 worker
就地缩放自己的参数分片。输出与单机全量梯度裁剪一致，不传输完整梯度。

## 算法

设各 worker 的梯度分片互不重叠，全局平方范数满足：

```text
||g||² = Σ_shard ||g_shard||²
```

每个 worker 先计算本地补偿求和 `math.fsum(g²)`，再对标量做 sum all-reduce，
最后统一应用：

```text
scale = min(1, max_norm / sqrt(global_squared_norm))
```

该分解在数学上等价于单机全量范数；使用 float64 时实测参数误差为 `0.0`，
远低于 `1e-6` 上限。裁剪在分片上原地执行，除少量标量和结果对象外不需要
全量缓冲区。

## API

```python
from shardclip import clip_local_shard

# all_reduce_sum 必须跨全部 worker 求和，并把同一个结果返回给每个 worker。
result = clip_local_shard(local_grad, max_norm, all_reduce_sum)

print(result.global_norm, result.scale, result.clipped)
```

`local_grad` 默认原地更新。需要保留输入时传入 `inplace=False`。所有分片必须
来自同一个全局梯度且互不重叠；若调用方自行复制完整参数，其同步通信不计入
本模块收益。

## 验收

运行真实多进程 TCP 验收：

```bash
python3 -m shardclip.benchmark --workers 4 --elements-per-worker 65536 --json
```

通信基线定义为稠密 ring all-gather：每个 worker 需要接收另外
`workers - 1` 个完整分片，即 `(W-1) * local_elements * bytes_per_parameter`
应用层字节。本模块每个 worker 只发送和接收一个 float64 标量，共 16 字节。
若实际系统的基线本来就是标量 all-reduce，则不能相对该基线再声明 30% 收益。

当前 4 worker、每分片 65536 个 float64 的结果：

| 指标 | 结果 | 门槛 |
| --- | ---: | ---: |
| 最大参数偏差 | `0.0` | `<= 1e-6` |
| 通信减少 | `99.99898%` | `>= 30%` |
| 显存增长（工作区） | `0.0239%` | `<= 20%` |
| 数值一致性 | 通过 | 必须通过 |

数值检查失败时，`communication.credited_reduction` 强制置为 `0.0`，
`report.passed` 为 `false`，即通信收益作废。通信量统计为应用层 payload；
TCP/IP 头、进程启动和验收侧的共享内存校验不计入协议通信。

## 测试

```bash
python3 -m unittest discover -s tests -v
```
