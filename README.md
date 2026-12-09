# scale_control — 低精度训练的确定性尺度控制模块

从零实现的低精度（FP16）训练尺度控制组件：动态损失尺度（loss scaling）
策略、跨 2/4/8 节点的确定性协调、掉线事务协议、优化器快照一致性，以及
面向四类压力场景（整批零梯度、极小更新、偶发溢出、节点掉线）的端到端
仿真与验收。**核心包仅依赖 Python 3.10+ 标准库**（FP16 用 `struct` 的
`"e"` 格式做真实舍入），测试与基准均可直接运行。

## 需求对照

| 需求 | 实现与证据 |
| --- | --- |
| 从零建立尺度控制模块 | `scale_control/controller.py`（自适应 + 固定基线同一接口）、`lowprec.py`、`dtypes.py`、`collectives.py`、`trainer.py` 等 12 个模块，无外部依赖 |
| 整批零梯度 | 全局 `gmax == 0` 判定为**合法提交轮**：优化器照常走（动量按定义衰减），尺度保持不变、不做除零；`tests/test_controller.py::test_zero_gradient_commits_and_holds_scale`、`tests/test_determinism.py::TestStressEvents` |
| 极小更新 | 尺度为 2 的幂且策略在安全包络内保持高尺度；`1e-8~3e-7` 量级在使用尺度下仍落在 FP16 正常区间（`1e-7 × 2^15 ≈ 3.3e-3 ≫ 最小正规数 6.1e-5`）；零/极小轮不参与包络增长，不会把尺度棘轮推高 |
| 偶发溢出 | 以**全局归约后的 `gmax × scale`** 对照 FP16 上界判定；溢出轮跳过优化器、尺度减半、清零增长计数；真实 `struct` FP16 转换产出 ±inf 与硬件一致；`test_overflow_skips_and_halves_scale` |
| 节点掉线 | 每轮一次成员屏障（允许的“多等一次同步”）；缺失节点使整轮**失败闭合**为 `skip_dropout`，控制器/优化器/误差缓冲全部保持上一快照，不产生半次更新；`TestDropoutTransaction` 断言掉线轮前后快照逐字段相等 |
| 2/4/8 节点推进/跳过位置/快照相同 | 决策只是全局归约统计的纯函数；参考归约用 `math.fsum`（正确舍入、与分组/顺序无关），坐标分片重建全局向量**逐位一致**；每个节点跑同一控制器副本并断言锁步。`tests/test_determinism.py` 对 2/4/8 比较决策签名、跳过位置、参数与完整优化器快照，全部相等（48 个测试通过） |
| 最终参数相对高精度路径差额 < 1e-6 | 双模式等价验证：精确尺度模式（2 的幂乘除在 FP64 下精确）差距 **0**；真实 FP16 舍入 + 误差反馈（error feedback，残差前馈使累计误差望远镜抵消）在 T=4096 时最大相对差距 **6.1e-8**（T=2048 基准场景 1.25e-7），均远小于 1e-6；`tests/test_equivalence.py` |
| 处理速度比固定尺度路径高 20% | `benchmarks/benchmark_scale.py` 同脚本/同内核/同集合通信，仅策略不同：代表性宽动态范围负载（400 轮、D=8192、8 节点、5 次交错计时）实测有效步吞吐加速 **约 1.55x（median/min 均 >1.5）**，脚本硬性断言 `>= 1.20`；确定性提交产出比 373/238 ≈ 1.57x 是加速来源 |
| 参数量之外资源增幅 ≤ 5% | 控制器常驻状态为 O(1) 标量与配置（无逐参数缓冲）；D=65536 时深对象核算附加 2624 B，占 FP32 参数 **1.0%**；定长数值状态仅 413 B，D=8192 时占 FP32 参数 1.26%；`tests/test_resource.py` |
| 可多等一次同步 | 每轮恰好一次成员屏障 `mesh.barrier()`（`metrics["sync_barriers"] == 轮数`）；控制判定不需要额外投票归约 |
| 不得长期压低尺度、抹掉有效步 | 下行只发生在真实溢出时（每次仅降一档）；增长由**近期有效梯度衰减包络**守卫、每干净轮可升一档，尖峰后 1~2 个干净轮即回到安全天花板；`test_recovery_after_spike_is_bounded`（6 次连续大溢出后 ≤6 轮恢复到 exp≥14） |
| 不得用单节点状态污染其他节点 | 决策输入只有全归约梯度统计；没有任何逐节点尺度/溢出投票通道。`test_single_node_local_overflow_cannot_pollute_global_decision` 构造 rank0 局部尖峰 + rank1 抵消，证明全局归约为小值时所有节点正常提交，而同一尖峰走局部判定必跳过；另有替换掉线受害者的拓扑无关轨迹测试 |

## 架构

```
scale_control/
  dtypes.py        FP16 边界常量、struct 批量转换、溢出/可表示性判定、包络指数
  controller.py    AdaptiveScaleController（包络守卫的快速恢复策略）
                   FixedScaleController（固定 2^16 基线，同一接口）
  lowprec.py       低精度内核：exact 模式 / 真实 FP16 模式 / 误差反馈补偿
  collectives.py   DeterministicMesh（2/4/8 节点仿真、成员屏障、掉线、
                   math.fsum 规范归约）；TorchCollective（可选 torch.distributed 适配器）
  scenario.py      确定性压力脚本：normal/zero/tiny/spike/dropout 五类轮次
  optimizer.py     FP64 SGD/动量 + state_dict 快照
  checkpoint.py    临时文件 + fsync + os.replace 原子 JSON 快照
  trainer.py       DistributedStressRunner：事务性轮次、N 控制器锁步、
                   轨迹/快照、run_topologies / compare_topologies
  equivalence.py   高精度 Oracle 与尺度控制低精度路径的 1e-6 等价验证
  resource.py      控制器状态/控制载荷字节与 5% 资源闸门
  __main__.py      python3 -m scale_control verify [--quick] [--json]
tests/             48 个 stdlib unittest（控制器/集合通信/确定性/等价/资源/机制）
benchmarks/
  benchmark_scale.py  速度 + 精度 + 资源硬性闸门基准
scripts/check.sh      compileall + 全部测试 + verify + benchmark 一键验收
```

## 核心策略

每轮流程（`DistributedStressRunner.run`）：

1. **成员屏障**：`mesh.barrier(round)` 模拟唯一允许的额外同步。脚本化掉线轮
   在此发现缺失 rank，所有存活节点达成一致，记录 `skip_dropout` 并终止该轮，
   控制器/优化器/补偿缓冲均不修改。
2. **全局梯度归约**： canonical 全局梯度按坐标块分片到 N 个节点，
   `allreduce_sum_vector` 用 `math.fsum` 逐坐标归约；分片互不重叠，重建结果
   与节点数无关、逐位相同。
3. **纯全局决策**：所有节点上的控制器副本以相同 `gmax`、`finite` 调用
   `observe`，状态转移完全确定并逐副本比对锁步。
4. **提交或跳过**：
   - 溢出（`gmax * 2**exp > 65504` 或非有限）→ `skip_overflow`，`exp -= 1`；
   - 零梯度 → 提交且尺度不变；
   - 其余 → 以衰减包络 `envelope = max(gmax, 0.9*envelope)`（仅统计
     `gmax > tiny_threshold` 的有效轮）计算增长天花板，干净轮按间隔升档；
   - 提交轮经低精度内核（exact 或真实 FP16，可选误差反馈）后执行 FP64 优化器。

尺度始终是 2 的幂：乘除尺度在 IEEE 浮点下是精确的指数调整，因此尺度变化本身
不引入数值漂移；FP16 舍入误差由误差反馈在累计意义上抵消。

## 快速使用

```python
from scale_control import (
    AdaptiveScaleController, ControllerConfig,
    DeterministicMesh, DistributedStressRunner,
    build_schedule, run_topologies, compare_topologies,
    run_equivalence, module_overhead_report,
)

# 1) 直接使用控制器：输入必须是“全局归约后”的最大绝对梯度
controller = AdaptiveScaleController(ControllerConfig(init_exp=16))
verdict = controller.observe(gmax=0.37)      # 本轮使用 2**16，返回提交/跳过与下一尺度
print(verdict.action, verdict.used_exp, verdict.next_exp)

# 2) 2/4/8 节点压力回放并比对轨迹与优化器快照
schedule = build_schedule(length=160)      # 含 zero/tiny/spike/dropout
results = run_topologies(schedule, dimension=24, world_sizes=(2, 4, 8),
                         momentum=0.9, record_snapshots=True)
report = compare_topologies(results)
assert report["all_identical"]

# 3) 与 FP64 高精度路径的 1e-6 等价验证
equiv = run_equivalence(rounds=4096, mode="fp16", compensate=True)
assert equiv.relative_gap <= 1e-6          # 实测约 6.1e-8

# 4) 资源闸门
assert module_overhead_report(dimension=65536)["passed"]
```

真实多节点 PyTorch 环境可将 `DeterministicMesh` 替换为
`TorchCollective`（懒加载 `torch.distributed`，`all_reduce(SUM/MAX)`）；
控制器与训练循环不需要改动。注意：不同后端的归约求和顺序可能有 ~1e-16 级
舍入差异，策略阈值留有裕量且决策只依赖标量统计；本仓库的跨节点逐位一致性
由规范归约参考网格保证并被测试锁定。

## 运行验收

```bash
python3 -m unittest discover -s tests -v   # 48 个测试
python3 -m scale_control verify            # 跨拓扑 + 等价 + 资源报告
python3 benchmarks/benchmark_scale.py      # 速度/精度/资源硬闸门
bash scripts/check.sh                      # 以上全部（约 25 秒）
```

`verify --json` 输出机器可读报告；`verify --quick` 跳过完整等价流用于冒烟。

## 本机实测结果（Ubuntu 24.04 / Python 3.12.3 / 16 核 / 纯标准库）

`python3 -m scale_control verify`（R=160，D=24，2/4/8 节点）：

- 闸门全部 PASS：`topology_traces_identical`、`topology_snapshots_identical`、
  `lockstep_clean`、`stress_scenarios_present`、`equivalence_1e-6`、
  `resource_overhead_5pct`。
- 自适应轨迹：160 轮中 146 提交、10 溢出跳过、4 掉线跳过；零 7 / 极小 9 /
  尖峰 10 / 掉线 4；每轮 1 次屏障，锁步违规 0。
- 等价差距：exact 尺度 `0.000e+00`；FP16+误差反馈 `6.110e-08`（限 1e-6）。
- 资源：D=16384 深对象附加占 FP64 参数 `2.0e-2`（占 FP32 约 3.8%，<5%）。

`python3 benchmarks/benchmark_scale.py`（R=400，D=8192，8 节点，5 次交错
计时，负载 normal  envelope 0.3..1.5 + 四类压力事件）：

| 策略 | 中位耗时 | 有效提交 | 溢出跳过 | 有效步/s（中位） |
| --- | --- | --- | --- | --- |
| fixed `2^16` | 1.39 s（min 1.34） | 238 | 158 | 170.9 |
| adaptive | 1.41 s（min 1.39） | 373 | 23 | 263.9 |

- 有效步吞吐加速 **1.544x（median）/ 1.510x（min）**（多次运行区间约
  1.51~1.58），闸门 `>= 1.20` PASS；提交产出比 373/238 = 1.567x
  （自适应仅 23 次溢出跳过，固定尺度 158 次）。
- FP16+EF 等价差距 `1.249e-07`；D=65536 模块附加占 FP32 参数 `1.00e-2`。

计时为共享主机上的端到端仿真值，绝对值随负载波动；基准用交错重复 + 中位数
抑制共模抖动，并以脚本内断言（而非固定打印值）作为验收依据。确定性与数值
结论由固定种子和 48 个测试锁定，不依赖计时。

## 设计边界与已知取舍

- 跨 2/4/8 的**逐位相同**在参考仿真中由规范 `math.fsum` 归约 + 坐标分片
  重建保证；真实 `torch.distributed` 的归约顺序不保证逐位一致，但策略决策
  基于带裕量的标量阈值，不会因 1e-16 级求和顺序翻转。
- 掉线语义采用**失败闭合整轮中止 + 快照回滚**：这是唯一能保证跨拓扑轨迹
  一致且不让缺失节点状态进入全局决策的语义；被中止轮不消耗优化器步骤，
  下一 round 节点重新参与。
- 误差反馈缓冲是低精度内核路径的可选逐参数缓冲（类比梯度内存），不属于
  尺度控制器的 O(1) 状态；速度基准使用无补偿的真实 FP16 内核以保持两条
  策略路径成本一致，1e-6 精度证据由带补偿的等价测试提供。
