"""End-to-end benchmark for the Rust-batched quantized dot product.

Run from the repository root:

    python3 bench/benchmark.py [N] [DIM] [CHUNK] [WORKERS]

Budgets enforced:
  * max relative error vs f64 reference  <= 1%
  * 10k pairs end-to-end (Rust call)     <= 30 ms
  * per-chunk Rust scratch working set   <= 64 MiB
"""

from __future__ import annotations

import array
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from qdot import (  # noqa: E402
    DEFAULT_CHUNK,
    DEFAULT_WORKERS,
    SplitMix64,
    batch_dot,
    reference_batch,
    scratch_bytes,
)

LATENCY_BUDGET_MS = 30.0
ERROR_BUDGET = 0.01
WORKING_SET_BUDGET = 64 * 1024 * 1024


def make_inputs(n: int, dim: int) -> tuple[array.array, array.array]:
    rng = SplitMix64(0x20261209)
    total = n * dim
    a = array.array("f", (rng.next_float() for _ in range(total)))
    b = array.array("f", (rng.next_float() for _ in range(total)))
    return a, b


def max_relative_error(
    got: array.array, reference: array.array, n: int
) -> tuple[float, int]:
    worst = 0.0
    worst_row = 0
    for row in range(n):
        ref = float(reference[row])
        denom = max(abs(ref), 1e-3)
        rel = abs(float(got[row]) - ref) / denom
        if rel > worst:
            worst = rel
            worst_row = row
    return worst, worst_row


def main() -> int:
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 10_000
    dim = int(sys.argv[2]) if len(sys.argv) > 2 else 256
    chunk = int(sys.argv[3]) if len(sys.argv) > 3 else DEFAULT_CHUNK
    workers = int(sys.argv[4]) if len(sys.argv) > 4 else DEFAULT_WORKERS

    a, b = make_inputs(n, dim)

    # Warm up: first call also pays any lazy allocation/page-fault costs.
    batch_dot(a, b, n, dim, chunk, workers)

    start = time.perf_counter()
    got = batch_dot(a, b, n, dim, chunk, workers)
    elapsed_ms = (time.perf_counter() - start) * 1e3

    reference = reference_batch(a, b, n, dim)
    worst, worst_row = max_relative_error(got, reference, n)
    scratch = scratch_bytes(workers, chunk, dim)

    print(f"n={n} dim={dim} chunk={chunk} workers={workers}")
    print(f"rust batch latency : {elapsed_ms:8.3f} ms  (budget {LATENCY_BUDGET_MS} ms)")
    print(f"max relative error : {worst * 100:8.4f} %  (budget {ERROR_BUDGET * 100} %, row {worst_row})")
    print(f"rust scratch set   : {scratch / 1048576:8.2f} MiB (budget 64 MiB)")
    print(f"input buffers      : {2 * n * dim * 4 / 1048576:8.2f} MiB (shared, not scratch)")

    passed = (
        elapsed_ms <= LATENCY_BUDGET_MS
        and worst <= ERROR_BUDGET
        and scratch <= WORKING_SET_BUDGET
    )
    print("ALL BUDGETS PASSED" if passed else "BUDGET VIOLATION")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
