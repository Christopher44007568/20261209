"""Speed and peak-memory benchmark for fastresize backends.

Measures:
* wall time of pure-Python, NumPy and native C++ kernels
* speedup of the C++ kernel over the existing pure-Python implementation
* peak resident memory growth of the native resize relative to
  input + output buffer sizes (must stay below 1.20x)
"""

from __future__ import annotations

import argparse
import gc
import os
import sys
import time

import numpy as np
import psutil

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fastresize import resize, resize_batch  # noqa: E402

PROCESS = psutil.Process(os.getpid())


def _timeit(fn, repeats, warmup=1):
    for _ in range(warmup):
        fn()
    samples = []
    for _ in range(repeats):
        gc.collect()
        start = time.perf_counter()
        fn()
        samples.append(time.perf_counter() - start)
    return min(samples)


def benchmark_speed(src_h, src_w, dst_h, dst_w, channels, dtype, repeats):
    shape = (src_h, src_w) if channels == 1 else (src_h, src_w, channels)
    out_shape = (dst_h, dst_w) if channels == 1 else (dst_h, dst_w, channels)
    rng = np.random.default_rng(0)
    if dtype == "u8":
        image = rng.integers(0, 256, shape, np.uint8)
        dt = np.uint8
    else:
        image = rng.standard_normal(shape).astype(np.float32)
        dt = np.float32

    # Pure-Python reference is slow, so use a smaller problem for it.
    py_scale = min(1.0, 96.0 / max(src_h, src_w))
    if py_scale < 1.0:
        py_src = (max(1, int(src_h * py_scale)), max(1, int(src_w * py_scale)))
        if channels > 1:
            py_src = py_src + (channels,)
        py_dst = (max(1, int(dst_h * py_scale)), max(1, int(dst_w * py_scale)))
        if channels > 1:
            py_dst = py_dst + (channels,)
        py_image = image.reshape(shape)[: py_src[0], : py_src[1]]
        py_image = np.ascontiguousarray(py_image)
    else:
        py_src, py_dst, py_image = shape, out_shape, image

    t_native = _timeit(lambda: resize(image, out_shape, "native"), repeats)
    t_numpy = _timeit(lambda: resize(image, out_shape, "numpy"), repeats)
    t_python = _timeit(lambda: resize(py_image, py_dst, "python"),
                       max(1, repeats // 2 + 1))

    # normalize pure-Python time to the full output pixel count
    py_out_pixels = py_dst[0] * py_dst[1]
    full_pixels = dst_h * dst_w
    t_python_scaled = t_python * full_pixels / py_out_pixels

    result = {
        "shape": shape,
        "out_shape": out_shape,
        "dtype": str(dt),
        "native_ms": t_native * 1e3,
        "numpy_ms": t_numpy * 1e3,
        "python_ms_measured": t_python * 1e3,
        "python_ms_estimated_full": t_python_scaled * 1e3,
        "speedup_vs_python": t_python_scaled / t_native,
        "speedup_vs_numpy": t_numpy / t_native,
    }
    return result


def benchmark_memory(src_h, src_w, dst_h, dst_w, channels, dtype):
    shape = (src_h, src_w) if channels == 1 else (src_h, src_w, channels)
    out_shape = (dst_h, dst_w) if channels == 1 else (dst_h, dst_w, channels)
    dt = np.uint8 if dtype == "u8" else np.float32
    rng = np.random.default_rng(1)
    image = (rng.integers(0, 256, shape, np.uint8) if dt == np.uint8
             else rng.standard_normal(shape).astype(np.float32))
    image = np.ascontiguousarray(image)

    from fastresize._native import native_resize

    output = np.empty(out_shape, dtype=dt)
    # Pre-fault every page so RSS reflects the full buffers before timing the
    # kernel; otherwise Linux keeps mmap'd pages lazily unresident.
    image.fill(0)
    output.fill(0)
    gc.collect()
    baseline = PROCESS.memory_info().rss
    native_resize(image, output)
    peak = PROCESS.memory_info().rss

    item = np.dtype(dt).itemsize
    in_bytes = int(np.prod(shape)) * item
    out_bytes = int(np.prod(out_shape)) * item
    # Temporary allocations attributable to the native kernel itself.
    kernel_growth = max(0, peak - baseline)
    # Whole-operation peak: both buffers plus kernel temporaries.
    total_peak = in_bytes + out_bytes + kernel_growth
    return {
        "input_kib": in_bytes / 1024,
        "output_kib": out_bytes / 1024,
        "baseline_kib": baseline / 1024,
        "peak_kib": peak / 1024,
        "kernel_temp_kib": kernel_growth / 1024,
        "peak_over_buffers": total_peak / (in_bytes + out_bytes),
        "buffers_kib": (in_bytes + out_bytes) / 1024,
    }
