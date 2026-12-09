# 20261209

百万级向量的余弦距离批处理库（C++17，header `include/cosdist/cosdist.h`）。

## 构建与运行

```bash
make            # 构建 build/cosdist_test 与 build/cosdist_bench
make test       # 23 项单元/数值/异常测试
./build/cosdist_bench [n] [dim] [k] [threads] [iters] [seed]
ANOMALY=1  ./build/cosdist_bench ...   # 注入 NaN，验证异常路径（不计性能）
NOVERIFY=1 ./build/cosdist_bench ...   # 跳过双精度参考排序校验
```

## 设计要点

- 距离定义：`d = 1 - cos(a, b)`，取值区间 `[0, 2]`；语料与查询先做 L2
  单位化，单位向量上余弦相似度即点积。
- 内核（`src/kernels.cc`）：AVX2 + FMA 的点积/范数/有限性检查，四路
  累加器隐藏 FMA 延迟；通过 `__builtin_cpu_supports` 运行时分发，不支持
  AVX2 的机器自动回退到标量内核，无需特殊编译选项。
- 并行（`src/cosdist.cc`）：`std::thread` 静态按行分片，默认线程数为
  `hardware_concurrency`，`num_threads=1` 可走纯串行路径。
- 数值异常：行内含 NaN/Inf、零范数行、非有限查询一律返回
  `Status::NumericalError` 并给出首个坏行号 `bad_row`；该次结果作废，
  压测不记录其性能（“数值异常时性能不计”）。
- TopK：`nth_element` + 局部排序，按距离升序、同距按索引升序。

## 验收口径

- 排序一致性：以 double 精度重算参考距离并 `partial_sort`，库结果 top-k
  逐位比对；仅当两个候选的参考距离差 `<= 2e-5` 时允许近邻互换。
- 耗时：`Compute` 内部用 `steady_clock` 统计归一化 + 距离的内核墙钟时间，
  多次迭代报中位数与最优值；压测另外打印含测试数据重建的端到端时间，
  数据生成不属于库工作量。
- 内存：float32 行主序连续存储，语料约 `4*n*dim` 字节，加上距离/工作
  缓冲，峰值 RSS 由 `getrusage(RUSAGE_SELF).ru_maxrss` 读取。

## 本机实测（20 核，AVX2/FMA，gcc 15，-O3）

| 配置 | 内核中位耗时 | 峰值 RSS | top-k 排序 |
| --- | --- | --- | --- |
| n=1,000,000, dim=96  | ~40 ms | 374 MiB | top-100 零偏差 |
| n=1,000,000, dim=128 | ~51 ms | 496 MiB | top-100 零偏差 |
| n=200,000, dim=100   | ~11 ms | 160 MiB | top-50 零偏差 |
| 异常注入（NaN 行）    | 不计性能 | 374 MiB | 返回 NumericalError + 坏行号 |

约束：总耗时 < 120 ms、峰值 RSS <= 512 MiB，上述配置均通过。
dim=128 时语料占 492 MiB，已贴近上限；更大 `n*dim` 规模需降低维度或改用
量化存储。
