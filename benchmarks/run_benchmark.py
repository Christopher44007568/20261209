#!/usr/bin/env python3
"""Compare ordered merging against a sort-and-filter baseline and enforce SLOs."""

from __future__ import annotations

import argparse
import gc
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "benchmarks"))

from baseline import SortingBaseline
from batch_merge import BatchResultMerger


def percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return 0.0
    rank = max(0, min(len(ordered) - 1, round(fraction * len(ordered)) - 1))
    return ordered[rank]


def run_round(merger_class, request_ids, order, cancelled, duplicate_ids, drain_every):
    expected_outputs = len(request_ids) - len(cancelled)
    mismatch_count = 0
    duplicate_output_count = 0
    emitted = 0
    seen_outputs: set[str] = set()
    merger = merger_class(request_ids)

    def consume(results):
        nonlocal mismatch_count, duplicate_output_count, emitted
        for result in results:
            emitted += 1
            if (
                result.request_id != request_ids[result.ordinal]
                or result.value != f"value:{result.request_id}"
            ):
                mismatch_count += 1
            if result.request_id in seen_outputs:
                duplicate_output_count += 1
            else:
                seen_outputs.add(result.request_id)

    for position, request_id in enumerate(order, 1):
        if request_id in cancelled:
            merger.cancel(request_id)
        merger.submit(request_id, f"value:{request_id}")
        if request_id in duplicate_ids:
            merger.submit(request_id, f"duplicate:{request_id}")
        if position % drain_every == 0:
            consume(merger.take_ready())
    consume(merger.take_ready())

    missing_output_count = expected_outputs - emitted
    correctness_errors = (
        mismatch_count + duplicate_output_count + abs(missing_output_count)
    )
    return correctness_errors, mismatch_count, duplicate_output_count, emitted


def benchmark(merger_class, request_ids, rounds, drain_every, seed):
    latencies: list[float] = []
    correctness_errors = 0
    mismatches = 0
    duplicate_outputs = 0
    emitted = 0
    started = time.perf_counter()

    for round_number in range(rounds):
        rng = random.Random(seed + round_number)
        order = list(request_ids)
        rng.shuffle(order)
        cancelled = set(rng.sample(request_ids, len(request_ids) // 20))
        duplicate_ids = set(rng.sample(request_ids, len(request_ids) // 8))
        round_started = time.perf_counter()
        errors, round_mismatches, round_duplicates, round_emitted = run_round(
            merger_class,
            request_ids,
            order,
            cancelled,
            duplicate_ids,
            drain_every,
        )
        latencies.append(time.perf_counter() - round_started)
        correctness_errors += errors
        mismatches += round_mismatches
        duplicate_outputs += round_duplicates
        emitted += round_emitted

    elapsed = time.perf_counter() - started
    return {
        "p50_ms": percentile(latencies, 0.50) * 1000,
        "p95_ms": percentile(latencies, 0.95) * 1000,
        "p99_ms": percentile(latencies, 0.99) * 1000,
        "throughput_results_per_s": emitted / elapsed,
        "correctness_errors": correctness_errors,
        "mismatches": mismatches,
        "duplicate_outputs": duplicate_outputs,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--rounds", type=int, default=100)
    parser.add_argument("--drain-every", type=int, default=64)
    parser.add_argument("--seed", type=int, default=20261209)
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args()

    if args.batch_size < 1 or args.rounds < 1 or args.drain_every < 1:
        parser.error("batch-size, rounds and drain-every must be positive")

    request_ids = [f"req-{index}" for index in range(args.batch_size)]
    gc.collect()
    gc.disable()
    try:
        for warmup in range(3):
            benchmark(
                BatchResultMerger,
                request_ids,
                1,
                args.drain_every,
                args.seed + warmup,
            )
            benchmark(
                SortingBaseline,
                request_ids,
                1,
                args.drain_every,
                args.seed + warmup,
            )

        optimized = benchmark(
            BatchResultMerger,
            request_ids,
            args.rounds,
            args.drain_every,
            args.seed,
        )
        baseline = benchmark(
            SortingBaseline,
            request_ids,
            args.rounds,
            args.drain_every,
            args.seed,
        )
    finally:
        gc.enable()

    speedup = (
        optimized["throughput_results_per_s"]
        / baseline["throughput_results_per_s"]
    )
    passed = (
        optimized["p95_ms"] <= 250.0
        and speedup >= 1.5
        and optimized["mismatches"] == 0
        and optimized["duplicate_outputs"] == 0
        and optimized["correctness_errors"] == 0
        and baseline["mismatches"] == 0
        and baseline["duplicate_outputs"] == 0
        and baseline["correctness_errors"] == 0
    )
    report = {
        "config": {
            "batch_size": args.batch_size,
            "rounds": args.rounds,
            "drain_every": args.drain_every,
            "seed": args.seed,
        },
        "optimized": optimized,
        "baseline": baseline,
        "throughput_speedup": speedup,
        "slo": {
            "p95_limit_ms": 250.0,
            "minimum_speedup": 1.5,
            "passed": passed,
        },
    }

    if args.as_json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        print(
            f"batch={args.batch_size} rounds={args.rounds} "
            f"drain_every={args.drain_every}"
        )
        print(
            f"optimized: p50={optimized['p50_ms']:.2f}ms "
            f"p95={optimized['p95_ms']:.2f}ms "
            f"p99={optimized['p99_ms']:.2f}ms "
            f"throughput={optimized['throughput_results_per_s']:.0f}/s"
        )
        print(
            f"baseline:  p50={baseline['p50_ms']:.2f}ms "
            f"p95={baseline['p95_ms']:.2f}ms "
            f"p99={baseline['p99_ms']:.2f}ms "
            f"throughput={baseline['throughput_results_per_s']:.0f}/s"
        )
        print(
            f"speedup={speedup:.2f}x mismatches={optimized['mismatches']} "
            f"duplicate_outputs={optimized['duplicate_outputs']} "
            f"slo={'PASS' if passed else 'FAIL'}"
        )

    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
