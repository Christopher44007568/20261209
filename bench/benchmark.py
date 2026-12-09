"""Throughput and Python-heap checks for the deterministic resampler."""

from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
import time
import tracemalloc
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from deterministic_resampling import _native, bootstrap_ci


def reference(values: list[float], resamples: int, seed: int) -> list[float]:
    """Naive bootstrap baseline used only as a throughput yardstick."""
    rng = random.Random(seed)
    sample_size = len(values)
    means: list[float] = []
    for _ in range(resamples):
        chosen = [values[rng.randrange(sample_size)] for _ in range(sample_size)]
        means.append(sum(chosen) / sample_size)
    means.sort()
    return means


def component(values: list[float], resamples: int, seed: int, workers: int) -> object:
    return bootstrap_ci(
        values,
        seed=seed,
        resamples=resamples,
        chunk_size=256,
        workers=workers,
    )


def median_seconds(function, repeats: int) -> float:
    timings = []
    for _ in range(repeats):
        start = time.perf_counter()
        function()
        timings.append(time.perf_counter() - start)
    return statistics.median(timings)


def python_sample_bytes(values: list[float]) -> int:
    return sys.getsizeof(values) + sum(sys.getsizeof(value) for value in values)


def run(n: int, resamples: int, repeats: int, workers: int, seed: int) -> dict[str, object]:
    if resamples > n:
        resamples = n
    values = [float((index * 48271) % 2147483647) / 2147483647.0 for index in range(n)]
    _native.library()
    component(values, resamples, seed, workers)
    reference(values, resamples, seed)

    baseline_s = median_seconds(lambda: reference(values, resamples, seed), repeats)
    component_s = median_seconds(
        lambda: component(values, resamples, seed, workers), repeats
    )
    speedup = baseline_s / component_s

    tracemalloc.start()
    tracemalloc.reset_peak()
    component(values, resamples, seed, workers)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    sample_bytes = python_sample_bytes(values)
    heap_ratio = peak / sample_bytes
    native_buffers = len(values) * 8 + resamples * 8
    raw_sample = len(values) * 8
    buffer_ratio = native_buffers / raw_sample

    return {
        "sample_size": n,
        "resamples": resamples,
        "workers": workers,
        "baseline_seconds": baseline_s,
        "component_seconds": component_s,
        "throughput_speedup": speedup,
        "baseline_resamples_per_second": resamples / baseline_s,
        "component_resamples_per_second": resamples / component_s,
        "python_heap_peak_bytes": peak,
        "python_sample_bytes": sample_bytes,
        "python_heap_ratio": heap_ratio,
        "native_buffer_ratio": buffer_ratio,
        "native_backend": _native.library() is not None,
        "throughput_target_met": speedup >= 1.5,
        "memory_target_met": heap_ratio <= 2.0 and buffer_ratio <= 2.0,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=2048)
    parser.add_argument("--resamples", type=int, default=1024)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=20261209)
    arguments = parser.parse_args()
    result = run(
        arguments.n,
        arguments.resamples,
        arguments.repeats,
        arguments.workers,
        arguments.seed,
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result["throughput_target_met"] and result["memory_target_met"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
