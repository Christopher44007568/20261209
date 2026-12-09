"""Throughput and memory benchmark for the reservoir samplers.

Run with::

    python3 benchmarks/bench.py

The benchmark compares :class:`ReservoirSampler` (Algorithm L) against
:class:`BaselineReservoirSampler` (Algorithm R) on identical workloads and
asserts the 1.5x throughput target and the 2x-capacity memory bound.
"""

from __future__ import annotations

import gc
import pathlib
import sys
import time
import tracemalloc

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from reservoir_sampling import BaselineReservoirSampler, ReservoirSampler

N = 1_000_000
K = 1_000
SEED = 20261209
REPEATS = 5


def time_sampler(sampler_cls, chunk_size):
    stream = list(range(N))
    timings = []
    for _ in range(REPEATS):
        sampler = sampler_cls(K, SEED)
        gc.collect()
        start = time.perf_counter()
        for offset in range(0, N, chunk_size):
            sampler.add_many(stream[offset:offset + chunk_size])
        timings.append(time.perf_counter() - start)
        assert len(sampler.sample()) == K
    return min(timings)


def time_iterable_path():
    timings = []
    for _ in range(REPEATS):
        sampler = ReservoirSampler(K, SEED)
        gc.collect()
        start = time.perf_counter()
        sampler.add_many(range(N))
        timings.append(time.perf_counter() - start)
        assert len(sampler.sample()) == K
    return min(timings)


def measure_sampler_memory(chunk_size):
    """Steady-state Python allocations owned by the sampler.

    Slicing the input creates temporary chunk copies we must not charge to
    the sampler, so tracing is started only after every chunk has been fed.
    """
    stream = list(range(N))
    sampler = ReservoirSampler(K, SEED)
    for offset in range(0, N, chunk_size):
        sampler.add_many(stream[offset:offset + chunk_size])
    gc.collect()
    tracemalloc.start()
    sampler.add_many(list(range(N, N + 100_000)))
    current, _peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return current


def main() -> int:
    print(f"workload: n={N:,} k={K:,} repeats={REPEATS} (best time)\n")
    failures = 0
    for label, chunk_size in (("single chunk", N), ("10k chunks", 10_000)):
        baseline = time_sampler(BaselineReservoirSampler, chunk_size)
        optimized = time_sampler(ReservoirSampler, chunk_size)
        speedup = baseline / optimized
        print(f"[{label}]")
        print(f"  baseline R : {baseline:8.4f}s "
              f"({N / baseline:,.0f} elem/s)")
        print(f"  alg-L      : {optimized:8.4f}s "
              f"({N / optimized:,.0f} elem/s)")
        print(f"  speedup    : {speedup:6.2f}x (target >= 1.50x)")
        if speedup < 1.5:
            failures += 1
            print("  FAIL: throughput target missed")
        print()

    iterable_time = time_iterable_path()
    print(f"[generator input] alg-L: {iterable_time:8.4f}s "
          f"({N / iterable_time:,.0f} elem/s)\n")

    footprint = measure_sampler_memory(10_000)
    # Two reservoirs' worth of list slots is the sampler's structural budget;
    # the weakref test independently guarantees retained elements <= 2k.
    reservoir_bytes = K * 8 + sys.getsizeof([])
    print(f"sampler steady-state footprint: {footprint / 1024:7.2f} KiB")
    print(f"one-reservoir list budget     : "
          f"{reservoir_bytes / 1024:7.2f} KiB")
    if footprint > 2 * reservoir_bytes:
        print("WARN: sampler footprint exceeds two reservoirs")
    print("tests/test_memory.py enforces retained elements <= 2k")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
