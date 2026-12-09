"""Throughput and memory gate for the linearpost C++ kernel.

Primary gate (the task's "Python baseline"):
    native fused kernel vs the pure-stdlib reference in
    ``linearpost.reference`` (same float32 semantics). The required speedup is
    >= 5x; this machine typically measures several hundred x.

Optional context:
    NumPy vectorized baseline (``np.maximum(x + bias, 0)``) when NumPy is on
    ``PYTHONPATH``; the native kernel is fused (one read of x + one write of
    y, bias stays cache-resident) and uses AVX2 plus row-level OpenMP.

Memory gate:
    the native engine allocates zero scratch and the Python wrapper's only
    per-call allocation is the one output tensor, measured with
    ``tracemalloc`` as <= 2.0x the input bytes (measured ~1.00x). The
    process-level in-place RSS probe lives in ``bench/memory_probe.py``.

Exit code is non-zero if either hard gate fails.
"""

from __future__ import annotations

import argparse
import array
import gc
import os
import sys
import time
import tracemalloc

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import linearpost as lp  # noqa: E402
from linearpost import reference as ref  # noqa: E402

SPEED_GATE = 5.0
MEMORY_GATE_RATIO = 2.0


def best_ms(fn, repeats: int) -> float:
    fn()  # warm-up (also absorbs first-time OpenMP team creation)
    samples = []
    for _ in range(repeats):
        start = time.perf_counter_ns()
        fn()
        samples.append((time.perf_counter_ns() - start) / 1e6)
    return min(samples)


def make_f32(n: int, k: int, seed_mod: int = 97) -> array.array:
    total = n * k
    return array.array("f", ((i * 1103515245 + 12345) % seed_mod / seed_mod - 0.5
                             for i in range(total)))


def make_bias(k: int) -> array.array:
    return array.array("f", ((j * 22695477 + 7) % 53 / 53 - 0.5 for j in range(k)))


def speed_vs_python_baseline(py_elements: int = 1_000_000, k: int = 1000):
    n = py_elements // k
    assert n * k == py_elements
    x = make_f32(n, k)
    bias = make_bias(k)
    out = array.array("f", [0.0]) * py_elements

    t_py = best_ms(lambda: ref.reference_flat(x, bias, n, k, "relu"), repeats=3)
    t_native_alloc = best_ms(
        lambda: lp.apply_flat(x, bias, n, k, "relu"), repeats=11
    )
    t_native_out = best_ms(
        lambda: lp.apply_flat(x, bias, n, k, "relu", out=out), repeats=11
    )

    speedup_alloc = t_py / t_native_alloc
    speedup_out = t_py / t_native_out
    print("=" * 96)
    print("SPEED vs pure-Python reference baseline  "
          f"(N={n}, K={k}, {py_elements / 1e6:.1f}M float32 elements)")
    print("=" * 96)
    print(f"{'backend':<34}{'best ms':>12}{'Melem/s':>12}{'speedup':>12}")
    print(f"{'pure-Python reference':<34}{t_py:>12.3f}"
          f"{py_elements / t_py / 1e3:>12.1f}{1.0:>11.2f}x")
    print(f"{'native C++ (new output)':<34}{t_native_alloc:>12.4f}"
          f"{py_elements / t_native_alloc / 1e3:>12.1f}{speedup_alloc:>11.1f}x")
    print(f"{'native C++ (reused out)':<34}{t_native_out:>12.4f}"
          f"{py_elements / t_native_out / 1e3:>12.1f}{speedup_out:>11.1f}x")
    print(f"\nGATE: native end-to-end speedup over Python baseline "
          f"{speedup_alloc:.1f}x >= {SPEED_GATE:.0f}x -> "
          f"{'PASS' if speedup_alloc >= SPEED_GATE else 'FAIL'}")
    return speedup_alloc


def speed_vs_numpy():
    try:
        import numpy as np
    except ImportError:
        print("\nNumPy not importable; skipping NumPy comparison "
              "(set PYTHONPATH to the site-packages that contains numpy).")
        return None

    from linearpost.numpy_ref import numpy_postprocess  # noqa: F401

    print("\n" + "=" * 96)
    print("SPEED vs NumPy vectorized baseline (context; not the hard gate)")
    print("=" * 96)
    rng = np.random.default_rng(20261209)
    worst = float("inf")
    for n, k, repeats in [(256, 1024, 11), (1024, 1024, 7), (4096, 4096, 3)]:
        x = rng.standard_normal((n, k)).astype(np.float32)
        bias = rng.standard_normal(k).astype(np.float32)
        gc.collect()
        t_np = best_ms(lambda: np.maximum(x + bias, 0.0), repeats=repeats)
        t_native = best_ms(lambda: lp.postprocess(x, bias, "relu"), repeats=repeats)
        ratio = t_np / t_native
        worst = min(worst, ratio)
        print(f"N={n:<5} K={k:<5} numpy={t_np:9.3f} ms  native={t_native:9.3f} ms"
              f"  speedup={ratio:7.2f}x")
    print(f"Minimum native-vs-NumPy speedup across cases: {worst:.2f}x")
    return worst


def memory_gate():
    print("\n" + "=" * 96)
    print("MEMORY gate (wrapper allocation accounting + engine scratch)")
    print("=" * 96)
    scratch = lp.kernel_scratch_bytes()
    n, k = 4000, 1000
    elements = n * k
    input_bytes = elements * 4
    x = make_f32(n, k)
    bias = make_bias(k)

    tracemalloc.start(25)
    y = lp.apply_flat(x, bias, n, k, "relu")
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    ratio = peak / input_bytes
    print(f"input tensor bytes            = {input_bytes / 1048576:8.2f} MiB")
    print(f"engine scratch bytes          = {scratch} (contract: 0)")
    print(f"tracemalloc peak call alloc   = {peak / 1048576:8.2f} MiB")
    print(f"peak / input                  = {ratio:8.3f}  "
          f"(gate < {MEMORY_GATE_RATIO:.1f})")
    print(f"output elements               = {len(y)} (exactly N*K, no tail padding)")
    ok = scratch == 0 and ratio < MEMORY_GATE_RATIO
    print(f"MEMORY GATE: {'PASS' if ok else 'FAIL'}")
    return ok, ratio


def main() -> int:
    parser = argparse.ArgumentParser(description="linearpost benchmark + gates")
    parser.add_argument("--skip-numpy", action="store_true")
    args = parser.parse_args()

    print(f"linearpost version {lp.library_version()} "
          f"(lib={lp.__file__})")
    speedup = speed_vs_python_baseline()
    if not args.skip_numpy:
        speed_vs_numpy()
    mem_ok, mem_ratio = memory_gate()

    speed_ok = speedup >= SPEED_GATE
    print("\n" + "#" * 96)
    print(f"GOAL CHECK: speedup_vs_python={speedup:.1f}x (>= {SPEED_GATE:.0f}x) "
          f"[{'PASS' if speed_ok else 'FAIL'}]; "
          f"memory_peak/input={mem_ratio:.3f} (< {MEMORY_GATE_RATIO:.1f}) "
          f"[{'PASS' if mem_ok else 'FAIL'}]")
    print("#" * 96)
    return 0 if speed_ok and mem_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
