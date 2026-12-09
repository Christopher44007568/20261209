"""Repeatable aggregation latency and retained-state benchmark."""

from __future__ import annotations

import argparse
import json
import math
import statistics
import time
import tracemalloc

from ensemble_consistency import EnsembleAggregator


def percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    index = max(0, math.ceil(fraction * len(ordered)) - 1)
    return ordered[index]


def build_case(
    member_count: int, label_count: int
) -> tuple[EnsembleAggregator, list[str]]:
    labels = [f"label-{index:03d}" for index in range(label_count)]
    members = [f"member-{index:03d}" for index in range(member_count)]
    aggregator = EnsembleAggregator(members, labels)
    for member_index, member_id in enumerate(members):
        weights = [
            1.0 / (1.0 + label_index)
            * (1.0 + (member_index % 7) / 20.0)
            for label_index in range(label_count)
        ]
        total = math.fsum(weights)
        aggregator.submit(
            member_id,
            1,
            {label: weight / total for label, weight in zip(labels, weights, strict=True)},
        )
    return aggregator, members


def run(member_count: int, label_count: int, iterations: int) -> dict[str, object]:
    aggregator, members = build_case(member_count, label_count)

    for _ in range(50):
        aggregator.snapshot()

    snapshot_latencies_ms: list[float] = []
    serialization_latencies_ms: list[float] = []
    for _ in range(iterations):
        started = time.perf_counter_ns()
        snapshot = aggregator.snapshot()
        snapshot_latencies_ms.append((time.perf_counter_ns() - started) / 1_000_000)
        started = time.perf_counter_ns()
        snapshot.to_dict()
        serialization_latencies_ms.append(
            (time.perf_counter_ns() - started) / 1_000_000
        )

    tracemalloc.start()
    memory_aggregator, memory_members = build_case(member_count, label_count)
    duplicate_rounds = min(50, iterations)
    cached = {
        member_id: _probabilities(label_count, member_id)
        for member_id in memory_members
    }
    for _ in range(duplicate_rounds):
        for member_id in memory_members:
            memory_aggregator.submit(
                member_id, 1, cached[member_id]
            )
    current, _ = tracemalloc.get_traced_memory()
    memory_snapshot = memory_aggregator.snapshot()
    _, snapshot_peak = tracemalloc.get_traced_memory()
    del memory_snapshot
    tracemalloc.stop()

    p95_snapshot = percentile(snapshot_latencies_ms, 0.95)
    return {
        "members": member_count,
        "labels": label_count,
        "iterations": iterations,
        "snapshot_p50_ms": percentile(snapshot_latencies_ms, 0.50),
        "snapshot_p95_ms": p95_snapshot,
        "snapshot_p99_ms": percentile(snapshot_latencies_ms, 0.99),
        "snapshot_max_ms": max(snapshot_latencies_ms),
        "snapshot_mean_ms": statistics.fmean(snapshot_latencies_ms),
        "to_dict_p95_ms": percentile(serialization_latencies_ms, 0.95),
        "retained_reports": memory_aggregator.retained_report_count,
        "active_members": len(memory_members),
        "state_bytes": current,
        "state_bytes_per_member": current / member_count,
        "snapshot_peak_bytes": snapshot_peak,
        "p95_under_30ms": p95_snapshot < 30.0,
    }


def _probabilities(label_count: int, member_id: str) -> dict[str, float]:
    member_index = int(member_id.rsplit("-", 1)[1])
    weights = [
        1.0 / (1.0 + label_index) * (1.0 + (member_index % 7) / 20.0)
        for label_index in range(label_count)
    ]
    total = math.fsum(weights)
    return {
        f"label-{index:03d}": weight / total
        for index, weight in enumerate(weights)
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--members", type=int, default=64)
    parser.add_argument("--labels", type=int, default=32)
    parser.add_argument("--iterations", type=int, default=1000)
    parser.add_argument("--max-p95-ms", type=float, default=30.0)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    if args.members < 1 or args.labels < 1 or args.iterations < 1:
        parser.error("members, labels and iterations must be positive")

    result = run(args.members, args.labels, args.iterations)
    result["target_p95_ms"] = args.max_p95_ms
    result["passed"] = float(result["snapshot_p95_ms"]) < args.max_p95_ms
    if args.json:
        print(json.dumps(result, sort_keys=True))
    else:
        print(
            f"members={args.members} labels={args.labels} "
            f"snapshot p95={result['snapshot_p95_ms']:.3f}ms "
            f"p99={result['snapshot_p99_ms']:.3f}ms "
            f"retained={result['retained_reports']} "
            f"state={result['state_bytes_per_member']:.1f}B/member"
        )
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
