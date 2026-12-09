"""Process-level peak-memory probe for the linearpost component.

Runs in a fresh interpreter (stdlib only, no NumPy import) and measures
``ru_maxrss`` for the memory-optimal in-place path on a 64 MiB float32 input:
the component allocates no output and no scratch, so peak resident memory must
stay below 2x the input bytes (the gate from the task brief). The functional
out-of-place wrapper's allocation accounting is checked separately in
``bench/benchmark.py`` with tracemalloc (~1.00x input).

Exit code 0 when the gate passes.
"""

from __future__ import annotations

import array
import os
import resource
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

# A fixed, modest OpenMP team keeps the probe deterministic on shared boxes;
# throughput benchmarking uses the default team size.
os.environ.setdefault("OMP_NUM_THREADS", "4")

import linearpost as lp  # noqa: E402


def main() -> int:
    n = k = 4096  # 16,777,216 float32 elements == 64 MiB
    elements = n * k
    input_bytes = elements * 4

    # Zero-filled resident buffer; values are irrelevant to the memory probe
    # and the kernel writes every element in place.
    x = array.array("f", [0.0]) * elements
    bias = array.array("f", [0.0]) * k

    # Warm up OpenMP team creation outside the measured steady region.
    lp.postprocess_inplace(x, bias, "relu")

    start = time.perf_counter_ns()
    lp.postprocess_inplace(x, bias, "relu")
    elapsed_ms = (time.perf_counter_ns() - start) / 1e6

    peak_rss_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak_rss_bytes = peak_rss_kb * 1024
    ratio = peak_rss_bytes / input_bytes

    print("=" * 80)
    print("MEMORY PROBE (fresh process, in-place fused kernel)")
    print("=" * 80)
    print(f"shape              = ({n}, {k}) float32")
    print(f"input bytes        = {input_bytes / 1048576:8.2f} MiB")
    print(f"peak RSS (ru_maxrss)= {peak_rss_kb / 1024:8.2f} MiB")
    print(f"peak RSS / input   = {ratio:8.3f}  (gate < 2.0)")
    print(f"kernel call        = {elapsed_ms:.3f} ms")
    print(f"engine scratch     = {lp.kernel_scratch_bytes()} bytes")
    ok = ratio < 2.0 and lp.kernel_scratch_bytes() == 0
    print("MEMORY PROBE:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
