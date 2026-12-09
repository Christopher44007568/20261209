#!/usr/bin/env python3
"""Deterministic acceptance benchmark for StableClusterer.

Run:
    python3 bench/validate_clustering.py --output artifacts/stable_cluster_validation.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import random
import resource
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from stable_clusters import StableClusterer, partition_signature  # noqa: E402


def blob_stream(
    seed: int,
    cluster_count: int,
    per_cluster: int,
    dimension: int,
    scale: float,
    spacing: float,
) -> list[tuple[str, tuple[float, ...]]]:
    rng = random.Random(seed)
    stream: list[tuple[str, tuple[float, ...]]] = []
    for cluster_index in range(cluster_count):
        center = [0.0] * dimension
        center[0] = (cluster_index % 3) * spacing
        center[1] = (cluster_index // 3) * spacing
        for sample_index in range(per_cluster):
            vector = tuple(
                center[axis] + rng.gauss(0.0, scale) for axis in range(dimension)
            )
            stream.append((f"c{cluster_index}-s{sample_index}", vector))
    return stream


def percentile(values: list[float], quantile: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, math.ceil(quantile * len(ordered)) - 1))
    return ordered[index]


def check_reorder() -> dict[str, Any]:
    stream = blob_stream(20261209, 8, 64, 32, 0.18, 6.0)
    reference = StableClusterer(radius=2.2)
    for sample_id, vector in stream:
        reference.add(vector, sample_id)
    expected = partition_signature(reference.labels())

    trial_signatures: list[tuple[tuple[str, ...], ...]] = []
    for trial in range(8):
        rng = random.Random(9000 + trial)
        reordered = stream[:]
        rng.shuffle(reordered)
        clusterer = StableClusterer(radius=2.2)
        for sample_id, vector in reordered:
            clusterer.add(vector, sample_id)
        trial_signatures.append(partition_signature(clusterer.labels()))

    passed = all(signature == expected for signature in trial_signatures)
    return {
        "passed": passed,
        "permutations": len(trial_signatures) + 1,
        "reference_cluster_count": len(expected),
        "reference_cluster_sizes": sorted(len(group) for group in expected),
        "all_permutations_match": passed,
    }


def check_lineage() -> dict[str, Any]:
    stream = blob_stream(4242, 4, 32, 16, 0.18, 6.0)
    clusterer = StableClusterer(radius=2.2)
    for sample_id, vector in stream:
        clusterer.add(vector, sample_id)

    initial_ids = [info.cluster_id for info in clusterer.clusters()]
    initial_c0_samples = [
        sample_id for sample_id, _vector in stream if sample_id.startswith("c0-")
    ]
    merge_result = clusterer.merge_clusters(initial_ids[:2], reason="acceptance")
    survivor = merge_result.survivor_id
    split_result = clusterer.split_cluster(survivor, k=2)

    labels = clusterer.labels()
    c0_anchor_stable = all(labels[sample_id] == initial_ids[0] for sample_id in initial_c0_samples)
    old_ids_resolve = all(
        clusterer.resolve_cluster_id(cluster_id) in {info.cluster_id for info in clusterer.clusters()}
        for cluster_id in initial_ids
    )
    event_kinds = [event.kind for event in clusterer.lineage_events()]

    return {
        "passed": c0_anchor_stable and old_ids_resolve and "merge" in event_kinds and "split" in event_kinds,
        "initial_cluster_ids": initial_ids,
        "merge_survivor": survivor,
        "split_retained_id": split_result.retained_id,
        "split_child_ids": list(split_result.child_ids),
        "c0_old_samples_remain_on_original_id": c0_anchor_stable,
        "all_initial_ids_resolve": old_ids_resolve,
        "event_kinds": event_kinds,
        "final_active_clusters": clusterer.resident_cluster_count,
    }


def check_cluster_budget() -> dict[str, Any]:
    rng = random.Random(30303)
    initial_peak = 20
    samples_per_cluster = 6
    clusterer = StableClusterer(radius=0.7)

    for cluster_index in range(initial_peak):
        center_x = cluster_index * 8.0
        for sample_index in range(samples_per_cluster):
            vector = (
                center_x + rng.gauss(0.0, 0.04),
                rng.gauss(0.0, 0.04),
                rng.gauss(0.0, 0.04),
            )
            clusterer.add(vector, f"peak-{cluster_index:02d}-{sample_index}")

    peak_after_arrival = clusterer.historical_peak_clusters
    ids = [info.cluster_id for info in clusterer.clusters()]
    for group_start in range(0, initial_peak, 5):
        clusterer.merge_clusters(ids[group_start:group_start + 5], reason="compaction")
    after_merge = clusterer.resident_cluster_count

    for info in list(clusterer.clusters()):
        clusterer.split_cluster(info.cluster_id, k=6)
    after_rebuild = clusterer.resident_cluster_count
    ratio_to_initial_peak = after_rebuild / initial_peak
    allowed = math.floor(initial_peak * 1.2 + 1e-12)

    invariant_ok = clusterer.within_peak_budget()
    return {
        "passed": (
            peak_after_arrival == initial_peak
            and after_merge == 4
            and after_rebuild <= allowed
            and invariant_ok
        ),
        "initial_peak_clusters": initial_peak,
        "peak_after_arrival": peak_after_arrival,
        "active_after_merge": after_merge,
        "active_after_split_rebuild": after_rebuild,
        "allowed_by_1_2x_initial_peak": allowed,
        "ratio_to_initial_peak": ratio_to_initial_peak,
        "engine_historical_peak": clusterer.historical_peak_clusters,
        "engine_peak_budget_limit": clusterer.stats()["peak_budget_limit"],
        "engine_within_budget": invariant_ok,
    }


def check_latency() -> dict[str, Any]:
    rng = random.Random(777)
    dimension = 128
    cluster_count = 32
    warmup_per_cluster = 12
    measured_updates = 2000
    centers = [
        [rng.uniform(-30.0, 30.0) for _ in range(dimension)]
        for _ in range(cluster_count)
    ]
    clusterer = StableClusterer(radius=8.0)

    for cluster_index, center in enumerate(centers):
        for sample_index in range(warmup_per_cluster):
            vector = tuple(value + rng.gauss(0.0, 0.25) for value in center)
            clusterer.add(vector, f"warm-{cluster_index}-{sample_index}")

    gc_collected = __import__("gc").collect()
    latencies_ms: list[float] = []
    for index in range(measured_updates):
        center = centers[index % cluster_count]
        vector = tuple(value + rng.gauss(0.0, 0.25) for value in center)
        started = time.perf_counter_ns()
        clusterer.add(vector, f"latency-{index}")
        latencies_ms.append((time.perf_counter_ns() - started) / 1_000_000.0)

    p50 = percentile(latencies_ms, 0.50)
    p95 = percentile(latencies_ms, 0.95)
    p99 = percentile(latencies_ms, 0.99)
    maximum = max(latencies_ms)
    return {
        "passed": p99 < 50.0 and maximum < 50.0,
        "dimension": dimension,
        "steady_cluster_count": clusterer.resident_cluster_count,
        "measured_updates": measured_updates,
        "gc_objects_collected_before_measurement": gc_collected,
        "p50_ms": p50,
        "p95_ms": p95,
        "p99_ms": p99,
        "max_ms": maximum,
        "budget_ms": 50.0,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate stable online clustering")
    parser.add_argument(
        "--output",
        default=str(ROOT / "artifacts" / "stable_cluster_validation.json"),
        help="JSON report path",
    )
    args = parser.parse_args()

    checks = {
        "reorder_invariance": check_reorder(),
        "merge_split_lineage": check_lineage(),
        "cluster_count_budget": check_cluster_budget(),
        "update_latency": check_latency(),
    }
    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "success": all(check["passed"] for check in checks.values()),
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "machine": platform.machine(),
            "cpu_count": os.cpu_count(),
            "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
        },
        "checks": checks,
    }

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    for name, check in checks.items():
        status = "PASS" if check["passed"] else "FAIL"
        print(f"[{status}] {name}")
        if name == "update_latency":
            print(
                "  p50={p50_ms:.4f}ms p95={p95_ms:.4f}ms "
                "p99={p99_ms:.4f}ms max={max_ms:.4f}ms".format(**check)
            )
        if name == "cluster_count_budget":
            print(
                "  peak={initial_peak_clusters} merge={active_after_merge} "
                "rebuild={active_after_split_rebuild} limit={allowed_by_1_2x_initial_peak}".format(**check)
            )
        if name == "reorder_invariance":
            print(f"  clusters={check['reference_cluster_count']} permutations={check['permutations']}")

    print(f"report written to {output_path}")
    return 0 if report["success"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
