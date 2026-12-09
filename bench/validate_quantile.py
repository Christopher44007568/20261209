#!/usr/bin/env python3
"""Validate the fixed-memory sliding-window quantile implementation.

The script is intentionally dependency-free.  It compares the summary with an
independent sorted-window reference across amplification, translation and
sliding checkpoints, measures update latency, and checks that resident summary
state remains at its warm-window size after a long stream.
"""
from __future__ import annotations

import argparse
import json
import math
import platform
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from stable_quantile import DEFAULT_PERCENTILES, SlidingWindowQuantile, relative_error  # noqa: E402

PERCENTILES = DEFAULT_PERCENTILES
TRANSFORMS = (
    (1.0, 0.0, "identity"),
    (1.0e3, 0.0, "amplify-1e3"),
    (1.0e6, 0.0, "amplify-1e6"),
    (1.0e12, -1.0e9, "huge-scale-and-translation"),
    (1.0e-9, 0.0, "down-scale"),
    (1.0, -10_000.0, "translate-negative"),
    (0.75, 250.0, "scale-and-translate"),
)


def reference_quantile(values: list[float], probability: float) -> float:
    ordered = sorted(values)
    if probability <= 0.0:
        return ordered[0]
    if probability >= 1.0:
        return ordered[-1]
    position = probability * (len(ordered) - 1)
    lower = math.floor(position)
    fraction = position - lower
    if lower >= len(ordered) - 1:
        return ordered[-1]
    low = ordered[lower]
    high = ordered[lower + 1]
    return low + (high - low) * fraction


def make_stream(kind: str, count: int, seed: int) -> list[float]:
    rng = random.Random(seed)
    if kind == "smooth":
        return [
            120.0
            + 18.0 * math.sin(index / 31.0)
            + 7.0 * math.cos(index / 11.0)
            + rng.gauss(0.0, 2.5)
            + (35.0 if index % 83 == 0 else 0.0) * rng.choice((-1.0, 1.0))
            for index in range(count)
        ]
    if kind == "heavy_tail":
        return [max(0.0, rng.lognormvariate(1.5, 1.4)) for _ in range(count)]
    if kind == "discrete":
        return [float(rng.choice((0.0, 1.0, 10.0, 100.0, 1000.0))) for _ in range(count)]
    if kind == "spiky":
        values = [100.0 + 20.0 * math.sin(index / 17.0) + rng.gauss(0.0, 1.0) for index in range(count)]
        for index in range(0, count, 137):
            values[index] += rng.choice((-900.0, 900.0))
        return values
    if kind == "uniform":
        return [rng.uniform(0.0, 10_000.0) for _ in range(count)]
    raise ValueError(kind)


def percentile(samples_ms: list[float], probability: float) -> float:
    ordered = sorted(samples_ms)
    index = min(len(ordered) - 1, max(0, math.ceil(probability * len(ordered)) - 1))
    return ordered[index]


def validate_correctness() -> dict[str, object]:
    max_relative_error = 0.0
    quantile_checks = 0
    order_checks = 0
    failures: list[str] = []
    matrix: list[dict[str, object]] = []

    for distribution in ("smooth", "heavy_tail", "discrete", "spiky", "uniform"):
        base = make_stream(distribution, 5000, 20261209 + len(distribution))
        for scale, shift, transform_name in TRANSFORMS:
            for window_size in (64, 256, 1024):
                summary = SlidingWindowQuantile(window_size)
                checkpoints = {
                    window_size - 1,
                    len(base) // 3,
                    2 * len(base) // 3,
                    len(base) - 1,
                }
                scenario_max_error = 0.0
                for index, base_value in enumerate(base):
                    summary.add(scale * base_value + shift)
                    if index not in checkpoints:
                        continue
                    start = index - window_size + 1
                    window = [scale * item + shift for item in base[start : index + 1]]
                    actual_values = summary.quantiles(PERCENTILES)
                    for probability, actual in zip(PERCENTILES, actual_values):
                        expected = reference_quantile(window, probability)
                        error = relative_error(actual, expected)
                        scenario_max_error = max(scenario_max_error, error)
                        max_relative_error = max(max_relative_error, error)
                        quantile_checks += 1
                        if error > 0.05:
                            failures.append(
                                f"{distribution}/{transform_name}/W{window_size}/"
                                f"i{index}/p{probability}: error={error}"
                            )
                    for previous, current in zip(actual_values, actual_values[1:]):
                        order_checks += 1
                        if previous > current:
                            failures.append(
                                f"order violation {distribution}/{transform_name}/W{window_size}/i{index}"
                            )
                matrix.append(
                    {
                        "distribution": distribution,
                        "transform": transform_name,
                        "scale": scale,
                        "shift": shift,
                        "window_size": window_size,
                        "max_relative_error": scenario_max_error,
                    }
                )

    return {
        "passed": not failures and max_relative_error <= 0.05,
        "max_relative_error": max_relative_error,
        "quantile_checks": quantile_checks,
        "order_checks": order_checks,
        "failures": failures[:20],
        "scenario_count": len(matrix),
        "worst_scenarios": sorted(matrix, key=lambda item: float(item["max_relative_error"]), reverse=True)[:10],
    }


def benchmark_latency(window_size: int, iterations: int = 3000) -> dict[str, object]:
    rng = random.Random(48048 + window_size)
    summary = SlidingWindowQuantile(window_size)
    for _ in range(window_size):
        summary.add(rng.gauss(1.0e6, 1.0e3))

    update_ms: list[float] = []
    update_and_query_ms: list[float] = []
    for _ in range(iterations):
        value = rng.gauss(1.0e6, 1.0e3)
        started = time.perf_counter_ns()
        summary.add(value)
        update_ms.append((time.perf_counter_ns() - started) / 1_000_000.0)

        started = time.perf_counter_ns()
        summary.quantiles(PERCENTILES)
        update_and_query_ms.append((time.perf_counter_ns() - started) / 1_000_000.0)

    p99 = percentile(update_ms, 0.99)
    maximum = max(update_ms)
    return {
        "window_size": window_size,
        "updates_measured": iterations,
        "update_p50_ms": percentile(update_ms, 0.50),
        "update_p95_ms": percentile(update_ms, 0.95),
        "update_p99_ms": p99,
        "update_max_ms": maximum,
        "query_default_percentiles_p99_ms": percentile(update_and_query_ms, 0.99),
        "budget_ms": 30.0,
        "passed_p99": p99 < 30.0,
        "passed_max": maximum < 30.0,
    }


def measure_memory() -> dict[str, object]:
    window_size = 4096
    rng = random.Random(77)
    summary = SlidingWindowQuantile(window_size)
    for _ in range(window_size):
        summary.add(rng.uniform(-1.0e12, 1.0e12))
    warm_bytes = summary.memory_bytes()

    for _ in range(100_000):
        summary.add(rng.uniform(-1.0e15, 1.0e15))
    after_bytes = summary.memory_bytes()
    return {
        "window_size": window_size,
        "warm_summary_bytes": warm_bytes,
        "after_100000_updates_bytes": after_bytes,
        "growth_bytes": after_bytes - warm_bytes,
        "fixed_capacity_slots": summary.window_size,
        "retained_samples": summary.size,
        "passed": summary.size == window_size and after_bytes <= warm_bytes + 128,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default=str(ROOT / "artifacts" / "quantile_validation.json"))
    args = parser.parse_args()

    correctness = validate_correctness()
    latency_small = benchmark_latency(4096)
    latency_large = benchmark_latency(100_000, iterations=2000)
    memory = measure_memory()
    passed = bool(
        correctness["passed"]
        and latency_small["passed_p99"]
        and latency_small["passed_max"]
        and latency_large["passed_p99"]
        and latency_large["passed_max"]
        and memory["passed"]
    )

    result = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "implementation": "stable_quantile.SlidingWindowQuantile",
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "constraints": {
            "max_relative_error": 0.05,
            "update_latency_p99_ms": 30.0,
            "summary_memory": "fixed by construction for a configured window capacity",
            "percentile_order": "nondecreasing",
        },
        "passed": passed,
        "correctness": correctness,
        "latency": {"window_4096": latency_small, "window_100000": latency_large},
        "memory": memory,
    }

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"correctness: {correctness['quantile_checks']} quantile checks, "
          f"max relative error={correctness['max_relative_error']:.3e}, "
          f"order checks={correctness['order_checks']}")
    for name, latency in (("W=4096", latency_small), ("W=100000", latency_large)):
        print(f"latency {name}: p50={latency['update_p50_ms']:.6f} ms "
              f"p99={latency['update_p99_ms']:.6f} ms max={latency['update_max_ms']:.6f} ms")
    print(f"memory W=4096: warm={memory['warm_summary_bytes']} B "
          f"after-long={memory['after_100000_updates_bytes']} B growth={memory['growth_bytes']} B")
    print(f"result: {'PASS' if passed else 'FAIL'} -> {output}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
