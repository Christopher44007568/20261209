# LoRA 多适配器顺序合并工具

`loramulti` 是一个仅依赖 Python 标准库的 LoRA 多适配器工具，支持按指定顺序合并、动态应用和反合并。默认基准银行包含 2 个 Transformer 风格块、`hidden=128`、`intermediate=448`、`vocab=25`、4 个 rank-4 适配器和 `alpha=4.0`。

## 能力与契约

- 顺序合并：`merge(names)` 按传入顺序把多个 LoRA delta 烘焙到同一基础权重。
- 动态应用：`apply(tokens, names)` 在不修改基础权重的情况下计算 LoRA 前向贡献。
- 反合并：`unmerge()` 支持全部撤销、后缀撤销和中间适配器移除；中间移除会按剩余顺序重建合并栈。
- 重复操作无漂移：已合并适配器再次调用 `merge` 会跳过；相同 `request_id` 返回同一结果。
- 基础输出可恢复：默认配置下，撤销后的权重指纹和前向输出字节与初始基础模型完全一致。
- SLO：300 个合并请求的 p95 低于 200 ms；适配器池与撤销日志的增量内存占基础模型递归足迹不超过 20%。

## 快速使用

```python
from loramulti import AdapterHub, LoraConfig

config = LoraConfig()  # 默认值与任务基准一致
hub = AdapterHub.with_adapters(n_adapters=4, config=config)
names = list(hub.adapter_names)
tokens = [0, 1, 2]

base_logits = hub.forward(tokens)

merge_result = hub.merge(names)
merged_logits = hub.forward(tokens)

# 不烘焙权重，直接计算带 LoRA 的前向结果
applied_logits = hub.apply(tokens, names)

unmerge_result = hub.unmerge_all()
assert unmerge_result.restored
assert hub.forward(tokens) == base_logits
```

`apply` 同时兼容 `hub.apply(tokens, names)` 和 `hub.apply(names, tokens)` 两种参数顺序。也可以使用请求对象：

```python
from loramulti import MergeRequest

hub.merge_request(MergeRequest(names=names, request_id="request-001"))
hub.unmerge([names[1], names[3]])
```

## 验证

运行单元测试：

```bash
python3 -m unittest discover -s tests -v
```

运行完整 300 请求基准并刷新 `artifacts/loramulti-bench.json`：

```bash
python3 -m loramulti --print-json
```

快速冒烟基准：

```bash
python3 -m loramulti --quick --no-write
```

基准报告包含延迟分位数、按适配器数量分组的 p95、内存记账、RSS 采样和全部正确性契约。退出码为 `0` 表示契约、p95 和内存闸门均通过。

## 本次基准结果

在 Python `3.14.4`、x86_64 Linux、固定种子 `20261209` 下运行完整配置（30 次预热、300 个请求），报告写入 `artifacts/loramulti-bench.json`：

- p95 合并延迟：`145.93 ms`，低于 `200 ms` 闸门；p99 为 `157.31 ms`。
- 按请求适配器数量的 p95：1 个 `47.47 ms`、2 个 `85.24 ms`、3 个 `117.84 ms`、4 个 `154.68 ms`。
- 内存增量比例：`14.69%`（工具开销 `1,419,652` 字节 / 基础模型递归足迹 `9,665,584` 字节），低于 `20%` 闸门。
- 动态应用与烘焙合并最大绝对差：`2.22e-16`；请求路径与状态化合并差异为 `0.0`。
- 重复合并为 no-op；全部反合并、三轮周期后的指纹和输出字节均恢复一致。

延迟会随机器负载变化；报告中的分位数和闸门判定由 `loramulti/benchmark.py` 在每次运行时重新计算。

## 模型与参数布局

默认基础模型参数数为 `298,112`：

| 组件 | 形状 | 参数数 |
| --- | --- | ---: |
| token embedding | `25 × 128` | 3,200 |
| 每块 `q` / `v` | `128 × 128` | 32,768 |
| 每块 `up` | `128 × 448` | 57,344 |
| 每块 `down` | `448 × 128` | 57,344 |
| 两个块合计 |  | 294,912 |

每个适配器覆盖全部 8 个目标矩阵，rank=4 时参数数为 `13,312`；4 个适配器合计 `53,248`。

## 精确反合并原理

普通浮点加法后直接做 `w + d - d` 不保证逐位恢复。实现在合并时对每个元素计算确定性的 float64 delta，并检查 `(w + d) - d` 是否等于原值。只有发生舍入不可逆的元素会进入撤销日志，记录其扁平索引和原始 float64 值。

撤销时按相同顺序重新计算 delta 并减去，再用日志覆盖需要修正的元素。每个目标都有撤销记录，因此没有修正项的目标也会执行逆运算。对后缀适配器直接按栈逆序撤销；移除中间适配器时先完整恢复基础银行，再按原顺序重放剩余适配器，避免多次浮点往返造成累积漂移。

适配器因子使用紧凑的 `array('d')` 行存储；基础权重使用普通嵌套列表以保持纯 Python 参考模型的直接可读性。内存报告中的 `base_model_parameter_bytes` 是递归运行时足迹，包含 Python float 对象和列表容器，而不是只计算 `参数数 × 8`；`tool_overhead_bytes` 由适配器池和当前合并栈撤销日志组成。

## 项目结构

- `loramulti/config.py`：默认配置与校验。
- `loramulti/model.py`：确定性模型、矩阵运算、前向和指纹。
- `loramulti/adapters.py`：LoRA A/B 因子与紧凑存储。
- `loramulti/hub.py`：顺序合并、请求幂等、动态应用和反合并。
- `loramulti/benchmark.py`：300 请求 SLO、内存和契约基准。
- `loramulti/__main__.py`：命令行入口。
- `tests/test_loramulti.py`：位级恢复、周期稳定性、部分移除和规模测试。
