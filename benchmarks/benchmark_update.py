"""Measure worst-case and steady-state update latency and bounded memory."""

from __future__ import annotations

import gc
import math
import sys
import time
import tracemalloc
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from standardized_metric import StandardizedMetric


def measure(window_size: int) -> tuple[float, float]:
    metric = StandardizedMetric(window_size)
    for index in range(window_size):
        metric.update(math.sin(index))

    elapsed_ms = []
    for index in range(min(window_size, 2_000)):
        start = time.perf_counter()
        metric.update(math.cos(index))
        elapsed_ms.append((time.perf_counter() - start) * 1_000.0)
    return max(elapsed_ms), sum(elapsed_ms) / len(elapsed_ms)


def main() -> None:
    for window_size in (1_000, 10_000, 100_000, 1_000_000):
        worst_ms, average_ms = measure(window_size)
        print(
            f"window={window_size:7d}  "
            f"max={worst_ms:.3f} ms  average={average_ms:.3f} ms"
        )

    metric = StandardizedMetric(32)
    tracemalloc.start()
    for index in range(500_000):
        metric.update(float(index % 101))
    gc.collect()
    current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    print(
        f"state={len(metric):2d} slots  "
        f"current={current / 1024:.1f} KiB  peak={peak / 1024:.1f} KiB"
    )


if __name__ == "__main__":
    main()
