# linearpost — C++ 线性层偏置 + 激活融合后处理组件

从空工程交付的 CPU 组件：用一个 C++ 内核**单遍完成**线性层输出的偏置相加与激活
（`y[n,k] = act(x[n,k] + bias[k])`），通过稳定的 C ABI + `ctypes` 向 Python
批量调用。零第三方运行时依赖（Python 标准库即可工作），NumPy 为可选加速对拍
路径。内核为 AVX2 8 路 SIMD + 标量尾块 + 运行时派发，大批次按行 OpenMP 并行；
无状态、无临时缓冲，因此空张量、不足一个数据块的尾宽、相邻批次紧接执行都与
参考实现一致，且不会残留上一批数据。

## 需求与验收映射

| 任务要求 | 实现方式 | 自动验证 |
| --- | --- | --- |
| 一次完成偏置和激活 | 单遍融合核：读 `x` 与 `bias`，直接写 `y`，支持 6 种激活 | `tests/test_linearpost.py`、`tests/test_numpy_parity.py` |
| 供 Python 批量调用 | `linearpost` 包（ctypes 绑定，缺库时自动 `build.sh`）；接受 NumPy `ndarray` 与标准库 `array` | `tests/` 全部用例、`examples/quickstart.py` |
| 空张量结果一致 | `N=0` 或 `K=0` 为合法 no-op，返回正确形状/类型的空数组；C 层空参安全 | `EmptyTensorTests`、NumPy 空形状用例、C++ 错误码用例 |
| 极端值不越界 | 全程 IEEE f32/f64；sigmoid 分支稳定、GELU 极值特判；`FLT_MAX+FLT_MAX→+inf` 与 NumPy 一致；有限极值不产生 NaN | `ExtremeValueTests`、`test_extreme_values_match_numpy_semantics`、C++ `test_extreme_values` |
| 不同尾块长度一致 | AVX2 主循环只处理完整 8 元素块，`K%8` 标量收尾；`K=0..80` 及 63/64/65/127/128/129/257/1025 全矩阵逐位对拍 | `TailParityTests`（relu/identity/leaky 逐位）、C++ 1788 项检查 |
| 尾块不污染下一批/跨批残留 | 绝不越界 load/store；无全局/持久缓冲（`scratch_bytes=0`）；每次调用独立；输出被毒化（NaN）后逐元素校验全覆盖 | `tests/test_cross_batch.py`、ctypes 金丝雀、ASan/UBSan、C++ 守卫/跨行填充测试 |
| 吞吐 ≥ Python 基线 5 倍 | 融合 + SIMD + 缓存友好 + 行并行；对纯 Python 参考基线实测约 **1100×**（门禁 5×） | `bench/benchmark.py` 退出码门禁 |
| 峰值内存 < 输入 2 倍 | 引擎零 scratch；功能调用 tracemalloc 峰值 = **1.00×** 输入；原地路径进程 RSS 探针 **1.22×** | `bench/benchmark.py`、`bench/memory_probe.py` |

一键复现全部检查：

```bash
./scripts/check.sh        # 构建 + C++/ASan 测试 + Python 44 项测试 + 基准门禁
```

## 快速开始

```bash
./build.sh                # 产出 src/liblinearpost.so（g++ -O3，自动处理 TMPDIR）
python3 examples/quickstart.py
python3 -m unittest discover -s tests -v
python3 bench/benchmark.py
python3 bench/memory_probe.py
```

NumPy 用法（最常见的 Python 批量调用方式）：

```python
import numpy as np
import linearpost as lp

x = np.random.default_rng(0).standard_normal((4096, 4096)).astype(np.float32)
bias = np.random.default_rng(1).standard_normal(4096).astype(np.float32)

y = lp.postprocess(x, bias, activation="relu")          # 融合 bias + ReLU，返回新数组
assert np.array_equal(y, np.maximum(x + bias, 0.0))       # 与 NumPy 参考逐位一致

out = np.empty_like(y)
lp.postprocess(x, bias, activation="relu", out=out)       # 写入调用方缓冲，零额外分配

lp.postprocess_inplace(x, bias, activation="relu")         # 原地，峰值内存最低

# 相邻 micro-batch 共享同一偏置，每次都是独立无状态调用
outputs = lp.postprocess_batch([batch_a, batch_b, batch_c], bias, "relu")
```

无 NumPy 时使用标准库缓冲区（`array.array('f'/'d')`，扁平 row-major，需给 `shape=(N,K)`）：

```python
import array
import linearpost as lp

x = array.array("f", [1.0, -2.0, 3.0, -4.0, 5.0, 6.0, 7.0, 8.0, 9.0])  # K=9，带 1 个尾 lane
b = array.array("f", [0.5] * 9)
y = lp.apply_flat(x, b, n=1, k=9, activation="relu")
# array('f', [1.5, 0.0, 3.5, 0.0, 5.5, 6.5, 7.5, 8.5, 9.5])
```

## API

| 函数 | 说明 |
| --- | --- |
| `postprocess(x, bias, activation="relu", *, alpha=0.01, out=None, shape=None)` | 主入口。NumPy `ndarray` 形状 `(N,K)` 或 `(K,)`（f32/f64）；非 NumPy 扁平缓冲配合 `shape=(N,K)`。返回同类型输出；给定 `out` 时写入并返回它 |
| `postprocess_inplace(x, bias, activation="relu", *, alpha=0.01)` | 原地计算并返回 `x`（NumPy 需 C 连续；支持 `array('f'/'d')`），不分配输出 |
| `postprocess_batch(batches, bias, activation="relu", *, alpha=0.01)` | 序列批量：3-D `ndarray (B,N,K)` 或 2-D 数组/`(flat, (N,K))` 元组序列，返回输出列表 |
| `apply_flat(x_flat, bias, n, k, activation=..., alpha=..., dtype=None, out=None)` | 显式扁平 `array`/buffer 入口，零 NumPy 依赖 |
| `library_version()` / `kernel_scratch_bytes()` / `activation_id(name)` | 版本、引擎 scratch（恒 0）、激活名→id |

激活集合（字符串名与 C id 一一对应，`none`/`linear` 是 `identity` 别名）：

| 激活 | id | 语义 | 数值一致性 |
| --- | --- | --- | --- |
| `identity` | 0 | `z`（仅加偏置） | f32 与参考/NumPy **逐位** |
| `relu` | 1 | `max(z, 0)`，NaN 传播（同 `np.maximum`） | **逐位** |
| `leaky_relu` | 2 | `z>=0 ? z : alpha*z`，`alpha` 默认 0.01 | **逐位** |
| `sigmoid` | 3 | 分支稳定 `1/(1+exp(-z))` / `exp(z)/(1+exp(z))` | f32 容差 ≤ 2e-6（实测 ~6e-8） |
| `tanh` | 4 | `tanh(z)`（libm） | 随机数据逐位/容差 |
| `gelu` | 5 | `0.5*z*(1+erf(z/√2))`，±inf 特判 | f32 容差 ≤ 2e-6（实测 ~5e-7） |

其中 `z = x + bias` 全程在输入 dtype 内按 IEEE-754 就近舍入；构建使用
`-ffp-contract=off`，不做 FMA 合并，因此 bias 相加与标量参考、NumPy 的 f32
加法具有相同舍入。

## 尾块与跨批安全设计

题目最关心的三类污染在内核层面被结构性消除，而不是靠测试侥幸：

- **尾块只走标量收尾**：AVX2 循环条件是 `j + 8 <= k`，只发射完整 8-lane
  `loadu/add/storeu`；剩余 `k % 8` 个元素由标量循环逐个读写。任何向量指令都
  不会触碰 `[0,k)` 之外的 lane，因此 `K=9` 这类“一块 + 1 尾”不会把完整向量
  越界写到同一行之后（行优先布局下那正是下一行/下一批的开头）。
- **行步长显式化**：C ABI 带 `ldx/ldy`（元素级行跨度，要求 `>= k`），内核按
  行指针偏移访问；Python 连续张量传 `k`，带填充的跨步输出由 C++ 跨步测试和
  ctypes 金丝雀验证填充槽位保持毒化值不变。
- **无状态、零 scratch**：内核不持有任何全局/持久缓冲，`linearpost_scratch_bytes()`
  恒为 0；每次调用的输出每个逻辑元素恰好写一次（向量块 + 标量尾覆盖全部
  `N*K`）。调用方复用输出缓冲时，上一批数据会被整体覆盖；测试用 NaN/位图案
  毒化输出后逐元素比对，任何漏写都会立即暴露。
- **并行不改变语义**：仅当 `N>=4 且 N*K>=4e6` 时用 OpenMP 按行静态划分，线程
  只写互不相交的输出行、只读共享 bias；小调用保持串行以避免线程唤醒开销。
  并行路径有 2048×2049（带 1 尾 lane）逐位对拍测试。
- **多层验证**：C++ 原生 1788 项检查（全尾宽 × 全激活 × 多 N、守卫金丝雀、
  跨步填充、200 轮变宽紧接调用、极端值、错误码、f64）；ASan+UBSan 构建零报告；
  Python 44 项测试含 704 次 NumPy 逐位对拍与 200 轮随机邻接批次。

## 性能与内存（本机实测）

环境：Ubuntu 26.04，g++ 15.2，Intel Core Ultra 7 265K（AVX2/FMA，20 逻辑核），
`scripts/check.sh` 实测（共享机器，数值随负载波动；门禁取最优值）：

| 基准（1,000,000 个 f32 元素，N=K=1000） | 最优耗时 | 吞吐 | 相对纯 Python 基线 |
| --- | --- | --- | --- |
| 纯标准库参考 `reference_flat`（真值基线） | 294.5 ms | 3.4 Melem/s | 1.0× |
| 原生 C++（每次新输出） | 0.267 ms | 3.75 Gelem/s | **1104×** |
| 原生 C++（复用 `out`） | 0.167 ms | 6.0 Gelem/s | **1765×** |

对照 NumPy 向量化基线（`np.maximum(x+bias,0)`，同一脚本输出）：

| 形状 | NumPy | 原生 | 加速 |
| --- | --- | --- | --- |
| 256×1024 | 0.165 ms | 0.049 ms | 3.41× |
| 1024×1024 | 0.466 ms | 0.181 ms | 2.58× |
| 4096×4096 | 71.5 ms | 15.5 ms | 4.60×（融合 + 行并行；机器竞争时仍 ≥4×） |

内存门禁：

| 指标 | 实测 | 门禁 |
| --- | --- | --- |
| 引擎单次调用 scratch（`linearpost_scratch_bytes`） | 0 B | 0 |
| 功能调用 tracemalloc 峰值 / 输入字节（4M 元素） | 1.000×（恰为一个输出张量） | `< 2.0` |
| 原地路径新进程 `ru_maxrss` / 64 MiB 输入（`bench/memory_probe.py`） | 1.222×（78.2 MiB） | `< 2.0` |

复现：`python3 bench/benchmark.py`（硬门禁为相对纯 Python 基线 ≥5× 且内存
ratio `<2`，失败返回非零）；`python3 bench/memory_probe.py`。可用
`OMP_NUM_THREADS=N` 限制并行度，`LINEARPOST_LIB=/path/to.so` 指定库路径。

## 目录结构

```
src/linear_post.h          C ABI、状态码、dtype/激活枚举
src/kernel.cpp              标量语义核 + AVX2 尾块核（运行时派发）+ OpenMP 行并行 + C ABI 实现
build.sh                    g++ 构建 src/liblinearpost.so（Python 包首次导入时也会自动调用）
CMakeLists.txt / Makefile   可选 CMake（含 ctest）与 make 入口
linearpost/
  _native.py                ctypes 加载/签名/状态码，缺库自动构建
  core.py                   postprocess / postprocess_inplace / postprocess_batch / apply_flat
  reference.py               纯标准库参考实现（对拍真值 + 5× 吞吐基线）
  numpy_ref.py              可选 NumPy 向量化参考
tests/
  test_linearpost.py        标准库契约/尾块/空张量/极端值/并行大核测试
  test_cross_batch.py       跨批残留、毒化输出、ABI 金丝雀、跨步填充
  test_numpy_parity.py      NumPy 逐位/容差对拍（无 numpy 自动跳过）
  cpp/test_kernel.cpp       C++ 原生契约测试（1788 项检查）
bench/benchmark.py          速度/内存门禁（退出码即验收）
bench/memory_probe.py       新进程 RSS < 2× 输入探针
examples/quickstart.py      可运行示例（有 numpy 用 numpy，否则 stdlib）
scripts/check.sh            一键：构建 → C++ 测试 → ASan → Python 测试 → 基准
```

## 构建与测试

```bash
./build.sh                                   # 直接 g++ 构建共享库
make check                                   # 等价于 scripts/check.sh
cmake -S . -B cmake-build -DCMAKE_BUILD_TYPE=Release
cmake --build cmake-build -j && (cd cmake-build && ctest --output-on-failure)
python3 -m unittest discover -s tests -v     # 无需 numpy（NumPy 用例自动 skip）
python3 -m pytest tests/ -q                  # 安装了 pytest/numpy 时跑全部 44 项
```

说明：本容器的 NumPy/pytest 位于 `/home/hj/.local/lib/python3.14/site-packages`，
而默认 `HOME` 指向 relay 目录，直接 `python3` 可能找不到 NumPy。`scripts/check.sh`
会自动探测并把该目录加入 `PYTHONPATH`；手动跑 NumPy 测试时可执行：

```bash
PYTHONPATH=/home/hj/.local/lib/python3.14/site-packages python3 -m pytest tests/ -q
```

## C ABI（供非 Python 调用方）

```c
int linearpost_apply(
    const void* x, int64_t n, int64_t k, const void* bias, void* y,
    int dtype,          // 0 = float32, 1 = float64
    int activation,     // 0 identity, 1 relu, 2 leaky_relu, 3 sigmoid, 4 tanh, 5 gelu
    double alpha,       // leaky ReLU 负斜率
    int64_t ldx, int64_t ldy);  // 行跨度（元素），连续张量传 k
// 返回 0 成功；负值为错误码：-1 空指针 / -2 形状 / -3 dtype / -4 激活 / -5 步长
uint64_t linearpost_scratch_bytes(void);   // 恒为 0
const char* linearpost_status_message(int code);
const char* linearpost_version(void);
```

空张量（`n==0` 或 `k==0`）返回 `0` 且不解引用任何指针。库仅依赖 libc/libm 与
可选 libgomp，C++17 编译，AVX2 路径通过函数级 target 属性 +
`__builtin_cpu_supports` 运行时派发，无 AVX2 的机器自动回退标量核。

## 范围

- 支持 CPU 上的 float32/float64 行优先张量；不涉及 fp16/bf16、GPU 或矩阵乘
  本身（本组件是线性层 matmul 之后的偏置+激活后处理）。
- 性能门禁的“Python 基线”定义为仓库内 `linearpost/reference.py` 的纯标准库
  语义参考（也是所有对拍的真值）；NumPy 对照数据仅作上下文展示。
