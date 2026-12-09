# layoutconv — Python 可调用的 C++ 四维张量布局转换库

在两组最常用的四维图像/张量内存布局 **NCHW** 与 **NHWC** 之间做逐元素精确转换：

- `NCHW`：轴顺序 `(N, C, H, W)`（PyTorch、cuDNN、多数 CV 栈）。
- `NHWC`：轴顺序 `(N, H, W, C)`（TensorFlow、TFLite、OpenCV DNN）。

核心用 C++17 实现为零第三方依赖的共享库（可选 OpenMP 并行），Python 侧通过
`ctypes` 调用稳定的 `extern "C"` ABI，**不需要 pybind11，也不需要在构建期安装
NumPy**。高层 API 直接接收 NumPy 数组并完整尊重其步长（strides）。

## 合同与保证

- **逐元素一致**：与 `numpy.transpose` 参考结果在所有形状/ dtype 上位一致
  （含 `NaN/Inf`、`float16`、复数、整数、`uint8` 等）。
- **非连续切片不错位**：任意 stride（含 `[::2]`、`[::-1]` 负步长、转置视图）都走
  通用四维跨步内核；连续常见路径走缓存分块二维转置快路径。
- **长度为 1 的维度与空张量稳定**：`dim=1` 走同一坐标逻辑；任意维为 0 时为
  确定性 no-op，目标形状仍正确分配/返回。
- **重复转换无残留状态**：库内不保存任何张量相关状态；30 次交替往返、20 次重复
  同构调用结果完全一致；源数组只读，调用前后字节不变。
- **性能**：典型单批（如 `(32,64,56,56)` float32，24.5 MiB）端到端中位数约
  1–3 ms，远低于 40 ms 预算；重负载 `(16,128,128,128)`（128 MiB）复用输出重复
  调用中位数约 20–27 ms，稳态原始 CV 多数 < 10%，bench 的轮次中位数 CV 闸门
  在共享主机争用下仍稳定 ≤ 10%（见 `bench/benchmark_report.json`）。
- **内存**：C++ 内核不分配临时缓冲；Python 仅分配一个与输入等字节数的输出数组，
  `tracemalloc` 实测峰值/输入 ≈ **1.001×**（限 1.2×）。

## 目录结构

```
include/layoutconv/c_api.h   # 稳定的 C ABI 头文件
cpp/layout_conv.cpp          # C++17 内核：分块转置快路径 + 通用跨步内核
layoutconv/                  # Python 包
  __init__.py                # 公共 API 导出
  core.py                    # convert / nchw_to_nhwc / nhwc_to_nchw / permute
  _native.py                 # ctypes 绑定、库定位与缺失时自动构建
tools/build_native.py        # 唯一构建入口（探测 OpenMP、可选 -march=native）
tests/test_c_api.cpp         # 3 万+ 项 C ABI 断言
tests/test_layoutconv.py     # 15 组 Python 合同测试（pytest / 独立运行均可）
bench/bench_cpp.cpp          # 原生内核基准
bench/bench.py               # 端到端合同验证（正确性/耗时/波动/内存 + JSON 报告）
examples/basic_usage.py      # 快速上手示例
scripts/run_checks.sh        # 一键：构建 + C++ 测试 + Python 测试 + bench
pyproject.toml / setup.py    # 可选 pip 安装（构建并捆绑 .so）
Makefile                     # make lib / cpp-test / test / bench / check
```

## 环境与构建

- 编译器：`g++`（或 `clang++`），支持 C++17；Linux 下自动探测并启用 OpenMP。
- Python：3.9+；高层 API 与测试/基准需要 NumPy（`pip install numpy pytest`）。
  仅使用 C ABI / `ctypes` 时无需 NumPy。

```bash
# 方式一：Makefile
make lib            # 生成 build/liblayoutconv.so
make cpp-test       # 构建并运行 C++ ABI 测试
make test           # C++ 测试 + pytest
make bench          # 运行 Python 合同基准
make check          # 全部校验

# 方式二：直接调用构建脚本
python3 tools/build_native.py          # 仅构建库
python3 tools/build_native.py --test   # 构建并运行 C++ 测试
python3 tools/build_native.py --bench  # 构建原生 C++ 基准

# 方式三：一键脚本（优先使用项目内 .venv）
./scripts/run_checks.sh

# 可选：pip 安装（会编译并把 .so 打进包内 layoutconv/_lib/）
pip install -e .[test]
```

若直接在仓库目录 `import layoutconv` 而 `build/liblayoutconv.so` 不存在，
`_native.py` 会自动调用 `tools/build_native.py` 完成构建；也可用环境变量
`LAYOUTCONV_LIB=/path/to/liblayoutconv.so` 指定库位置，用 `LAYOUTCONV_NATIVE=0`
关闭 `-march=native`。

## 快速使用

```python
import numpy as np
import layoutconv as lc

nchw = np.random.randn(8, 32, 56, 56).astype(np.float32)
nhwc = lc.nchw_to_nhwc(nchw)          # shape (8, 56, 56, 32), C-contiguous
back = lc.nhwc_to_nchw(nhwc)           # shape (8, 32, 56, 56)
assert np.array_equal(back, nchw)     # 逐元素精确往返

# 显式布局参数（大小写/分隔符不敏感）
y = lc.convert(nchw, "NCHW", "NHWC")

# 非连续切片同样正确（内部按 x.strides 寻址）
view = nchw[:, :, ::2, ::2]
print(lc.nchw_to_nhwc(view).shape)     # (8, 28, 28, 32)

# 通用四维置换，约定与 numpy.transpose(axes) 相同
print(lc.permute(nchw, (0, 2, 3, 1)).shape)
```

完整示例见 `examples/basic_usage.py`。

## API

| 接口 | 说明 |
| --- | --- |
| `layoutconv.convert(x, src, dst, *, threads=None, out=None)` | 在 `"NCHW"`/`"NHWC"` 间转换；返回新的 C 连续数组。`threads=None` 使用调优默认（本机封顶 8 线程），`0` 表示用运行时全部核。 |
| `layoutconv.nchw_to_nhwc(x, *, threads=None, out=None)` | NCHW → NHWC 便捷函数。 |
| `layoutconv.nhwc_to_nchw(x, *, threads=None, out=None)` | NHWC → NCHW 便捷函数。 |
| `layoutconv.permute(x, axes, *, threads=None)` | 任意四维置换，`out.shape[k] == x.shape[axes[k]]`，与 `numpy.transpose` 同约定。 |
| `layoutconv.version()` / `default_threads()` | 原生库版本与默认线程数。 |
| C ABI `layoutconv_permute4(...)` | 见 `include/layoutconv/c_api.h`，strides 以**元素**为单位，`NULL` 表示 C 连续；另含 `layoutconv_nchw_to_nhwc` / `layoutconv_nhwc_to_nchw` 便捷入口。 |

支持的 dtype：按元素字节数分派 1/2/4/8 字节快路径（`uint8/int8`、`float16/uint16`、
`float32/int32`、`float64/int64/complex64`），其余宽度走逐元素 `memcpy` 回退；
转换是纯位拷贝，不做任何算术，因此浮点值（含 NaN/Inf、次正规数）保持不变。

## 实现要点

1. **归约为二维转置**：连续 NCHW 中每个 batch 是一个 `(C, H*W)` 行主序矩阵，
   NHWC 中对应 `(H*W, C)`；反向同理。规范转换因此是逐 batch 的矩阵转置。
2. **缓存分块**：`32×32` tile，任务按 `(batch, tile_row, tile_col)` 扁平化，
   OpenMP `schedule(static)` 并行；tile 工作集落在 L1/L2，读/写两侧的缓存行都被
   充分利用。小张量（< 65536 元素）或单线程时自动串行，避免并行开销与尾延迟。
3. **通用跨步内核**：非连续输入（切片、反转、转置视图）使用四层嵌套坐标 +
   增量偏移，按目标轴 stride 反查源轴 stride，OpenMP `collapse(4)` 并行；
   负 stride 由 NumPy 调整后的数据指针 + 有符号 stride 正确支持。
4. **零残留、零额外分配**：内核只经 `const void*` 读源、写目标；不使用全局可变
   缓存，不分配暂存缓冲；OpenMP 线程池由运行时在进程内复用。
5. **参数校验**：空指针、非法维度/负维、非排列 perm、shape 与 perm 不一致、
   `itemsize<=0` 等都返回错误码并填充错误串，Python 侧抛 `LayoutConvError`。

## 验证与实测

```bash
# 正确性 + 性能 + 内存合同（退出码非 0 表示闸门失败，报告写入 bench/benchmark_report.json）
.venv/bin/python bench/bench.py

# 仅 Python 测试
.venv/bin/python -m pytest tests -q
# 无 pytest 时：
.venv/bin/python tests/test_layoutconv.py

# C++ ABI 测试（30k+ 断言，覆盖全排列/跨步/负步长/空张量/错误参数/幂等）
python3 tools/build_native.py --test

# 纯内核基准（预分配复用缓冲，输出各线程数的 best/median/p95/CV）
python3 tools/build_native.py --bench && ./build/bench_cpp
```

测试矩阵覆盖 9 组形状 × 9 种 dtype、11 种跨步视图（含 `[::-1]` 负步长与
`np.transpose` 视图）、5 种空张量、24 种置换、30 次交替往返与输入字节校验。

实测环境：Intel Core Ultra 7 265K（20 核，无超线程）、Ubuntu 26.04、g++ 15、
NumPy 2.5.5、Python 3.12/3.14。代表性结果（以 `bench/benchmark_report.json`
当次运行为准）：

|  Workload  |  路径 | 中位数 | 波动 | 闸门 |
| --- | --- | --- | --- | --- |
| `(32,64,56,56)` f32（24.5 MiB）默认调用（含输出分配） | Python API | ~1–3 ms | 随主机负载 | `<40 ms` ✓ |
| `(16,128,128,128)` f32（128 MiB）复用 `out` 重复调用 | 同一 C++ 内核 | ~20–27 ms | 轮次中位数 CV ~3–9%；逐调用原始 CV 通常 5–13%（共享负载） | `<40 ms` / 轮次 CV `≤10%` ✓ |
| 峰值 traced 内存 / 输入字节 | `tracemalloc` | ≈ 1.001× | — | `≤1.2×` ✓ |

> 测量口径：`bench.py` 对重负载序列同时报告逐调用的原始 CV、剔除最慢 10% 调度尾
> 后的稳态 CV，以及 6 轮 × 21 次的**轮次中位数 CV**（波动闸门）。轮次中位数对共享
> 主机上偶发的邻居 CPU 突发/内存回收停顿稳健；在安静机器上逐调用原始 CV 本身即
> 低于 10%（`bench/bench_cpp` 的固定亲和原生基准显示 128 MiB 序列 CV 约 3–7%）。
> 极小张量（亚毫秒）的端到端 CV 会被 Python/ctypes/分配与调度噪声放大，因此矩阵
> 行只展示 best/median，完整分布写入 JSON。

## 故障排查

- `import layoutconv` 触发自动构建失败：确认有 `g++`/`clang++` 与 C++17；或手动
  执行 `python3 tools/build_native.py`，并用 `LAYOUTCONV_LIB` 指向生成的 `.so`。
- 受限环境 `/tmp` 为很小的 tmpfs 时，构建脚本会把编译器临时目录放到 `build/tmp`
  （也可自行 `export TMPDIR=...`）。
- 无 NumPy 环境：可直接 `ctypes` 调用 `include/layoutconv/c_api.h` 声明的 C ABI，
  或使用 `tests/test_c_api.cpp` 演示的原生用法。

## 许可证

MIT（见仓库提交历史中的 LICENSE 约定；本项目为从零实现）。
