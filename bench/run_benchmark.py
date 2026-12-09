"""Entry point: prints speed/memory tables and validates the 6x / 1.2x goals."""

from __future__ import annotations

import argparse
import gc
import time

import numpy as np

from benchmark import benchmark_memory, benchmark_speed
from fastresize import resize, resize_batch

SPEED_CASES = [
    # (src_h, src_w, dst_h, dst_w, channels, dtype)
    (480, 640, 240, 320, 3, "u8"),
    (240, 320, 960, 1280, 3, "u8"),
    (512, 512, 384, 384, 1, "u8"),
    (512, 512, 768, 768, 4, "u8"),
    (480, 640, 240, 320, 3, "f32"),
]

MEMORY_CASES = [
    (1080, 1920, 720, 1280, 3, "u8"),
    (720, 1280, 1080, 1920, 3, "u8"),
]


def print_speed_table(repeats):
    print("=" * 104)
    print("SPEED (milliseconds, best of %d runs)" % repeats)
    print("=" * 104)
    header = (f"{'case':<28}{'native':>10}{'numpy':>10}"
              f"{'py(meas)':>12}{'py(full)':>12}{'x vs py':>10}{'x vs np':>10}")
    print(header)
    worst_py = float("inf")
    for case in SPEED_CASES:
        r = benchmark_speed(*case, repeats=repeats)
        label = f"{r['shape']}->{r['out_shape']}"
        print(f"{label:<28}{r['native_ms']:>10.3f}{r['numpy_ms']:>10.3f}"
              f"{r['python_ms_measured']:>12.3f}"
              f"{r['python_ms_estimated_full']:>12.3f}"
              f"{r['speedup_vs_python']:>10.2f}"
              f"{r['speedup_vs_numpy']:>10.2f}")
        worst_py = min(worst_py, r["speedup_vs_python"])
    print(f"\nMinimum speedup vs pure Python: {worst_py:.2f}x (target >= 6x)")
    return worst_py


def print_memory_table():
    print("\n" + "=" * 104)
    print("PEAK MEMORY (native kernel)")
    print("=" * 104)
    print(f"{'case':<34}{'input KiB':>12}{'output KiB':>13}"
          f"{'kernel temp KiB':>17}{'peak/buffers':>15}")
    worst = 0.0
    for case in MEMORY_CASES:
        m = benchmark_memory(*case)
        label = f"{case[0]}x{case[1]} -> {case[2]}x{case[3]} c{case[4]} {case[5]}"
        print(f"{label:<34}{m['input_kib']:>12.1f}{m['output_kib']:>13.1f}"
              f"{m['kernel_temp_kib']:>17.1f}{m['peak_over_buffers']:>15.4f}")
        worst = max(worst, m["peak_over_buffers"])
    print(f"\nWorst total peak / (input+output): {worst:.4f} (target < 1.20)")
    return worst


def benchmark_batch_api():
    print("\n" + "=" * 104)
    print("BATCH API (mixed sizes/channels/dtypes)")
    print("=" * 104)
    rng = np.random.default_rng(3)
    images = [
        rng.integers(0, 256, (480, 640, 3), np.uint8),
        rng.integers(0, 256, (300, 400), np.uint8),
        rng.standard_normal((256, 256, 4)).astype(np.float32),
        rng.integers(0, 256, (128, 96, 3), np.uint8),
    ]
    shapes = [(240, 320, 3), (600, 800), (128, 128, 4), (200, 150, 3)]

    gc.collect()
    t0 = time.perf_counter()
    outs = resize_batch(images, shapes, backend="native")
    elapsed = time.perf_counter() - t0
    total_out = sum(o.size for o in outs)
    for img, shape, out in zip(images, shapes, outs):
        expected = shape if len(shape) == img.ndim else shape + (img.shape[2],)
        assert out.shape == expected
    print(f"resized {len(images)} images, {total_out} output pixels in "
          f"{elapsed * 1e3:.2f} ms")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    worst_py = print_speed_table(args.repeats)
    worst_mem = print_memory_table()
    benchmark_batch_api()
    ok = worst_py >= 6.0 and worst_mem < 1.20
    print("\nGOAL CHECK:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
