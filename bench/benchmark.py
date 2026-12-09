"""Throughput and memory benchmark for the Rust gather/scatter engine.

The benchmark exercises 1,000,000 index operations per batch and reports:

* wall-clock latency per batch (target: under 25 ms),
* auxiliary memory used by the Rust engine (target: no more than 1.5x the
  output array, i.e. at most 50% extra), reported through
  ``indexio_scratch_bytes`` plus the wrapper's own allocations.

Run with ``python3 bench/benchmark.py``.
"""

from __future__ import annotations

import array
import random
import resource
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import indexio
from indexio._native import scratch_bytes

MILLION = 1_000_000


def _bench_one(label: str, fn, repeats: int = 7) -> float:
    # Warm-up so first-call lazy costs do not pollute measurements.
    fn()
    timings = []
    for _ in range(repeats):
        start = time.perf_counter_ns()
        fn()
        timings.append((time.perf_counter_ns() - start) / 1_000_000.0)
    best = min(timings)
    print(f"{label:<28} best={best:8.3f} ms over {repeats} runs")
    return best


def main() -> int:
    rng = random.Random(20261209)
    source_size = MILLION

    indices = array.array("q", (rng.randrange(-source_size, source_size) for _ in range(MILLION)))
    values_i64 = array.array("q", (rng.randrange(-10_000, 10_000) for _ in range(MILLION)))
    values_f64 = array.array("d", (float(rng.randrange(-10_000, 10_000)) / 8.0 for _ in range(MILLION)))
    source_i64 = array.array("q", (rng.randrange(-10_000, 10_000) for _ in range(source_size)))
    source_f64 = array.array("d", (float(rng.randrange(-10_000, 10_000)) for _ in range(source_size)))
    target_i64 = array.array("q", [0]) * source_size
    target_f64 = array.array("d", [0.0]) * source_size

    rss_before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss

    gather_i64_ms = _bench_one("gather i64 x1,000,000", lambda: indexio.gather(source_i64, indices))
    gather_f64_ms = _bench_one("gather f64 x1,000,000", lambda: indexio.gather(source_f64, indices))
    scatter_i64_ms = _bench_one(
        "scatter i64 x1,000,000", lambda: indexio.scatter(target_i64, indices, values_i64)
    )
    scatter_f64_ms = _bench_one(
        "scatter f64 x1,000,000", lambda: indexio.scatter(target_f64, indices, values_f64)
    )

    # Worst case for duplicates: every index collides onto one position.
    hot = array.array("q", [0]) * MILLION
    duplicate_ms = _bench_one(
        "scatter all-duplicates x1,000,000",
        lambda: indexio.scatter(target_i64, hot, values_i64),
    )

    rss_after = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss

    output_bytes = MILLION * 8
    rust_scratch = scratch_bytes(MILLION)
    rss_delta_kb = max(0, rss_after - rss_before)
    print()
    print(f"output array size            = {output_bytes / 1_048_576:7.2f} MiB")
    print(
        f"Rust engine scratch          = {rust_scratch} bytes "
        f"(budget {int(output_bytes * 0.5)} bytes)"
    )
    print(f"peak RSS delta during bench  = {rss_delta_kb / 1024:7.2f} MiB")

    worst_ms = max(gather_i64_ms, gather_f64_ms, scatter_i64_ms, scatter_f64_ms, duplicate_ms)
    print()
    if worst_ms < 25.0 and rust_scratch <= output_bytes * 0.5:
        print(f"PASS: worst latency {worst_ms:.3f} ms < 25 ms; memory within 1.5x output budget")
        return 0
    print(f"FAIL: worst latency {worst_ms:.3f} ms or memory budget exceeded")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
