#!/usr/bin/env python3
"""Validate streaming weighted statistics against an independent reference.

The script is dependency-free.  Every scenario compares the online and
chunk-merged statistics with a brute-force ``math.fsum`` reference, exercises
zero weights, duplicate ``update_id`` / ``chunk_id`` replays and extreme
weight ratios, and measures batch merge latency for object and JSON inputs.
Results are written to ``artifacts/weighted_validation.json``.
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

from weightedstats import (  # noqa: E402
    WeightedStats,
    WeightedSummary,
    relative_error,
)

ERROR_LIMIT = 0.001
LATENCY_BUDGET_MS = 20.0


def make_records(count: int, seed: int) -> list[tuple[float, float]]:
    rng = random.Random(seed)
    return [(rng.uniform(-500.0, 500.0), rng.uniform(0.05, 25.0)) for _ in range(count)]


def reference_stats(records: list[tuple[float, float]]) -> dict[str, float] | None:
    positive = [(x, w) for x, w in records if w > 0.0]
    if not positive:
        return None
    total_weight = math.fsum(w for _, w in positive)
    mean = math.fsum(x * w for x, w in positive) / total_weight
    variance = math.fsum(w * (x - mean) ** 2 for x, w in positive) / total_weight
    return {
        "total_weight": total_weight,
        "mean": mean,
        "variance": variance,
        "minimum": min(x for x, _ in positive),
        "maximum": max(x for x, _ in positive),
    }


def stats_error(
    summary: WeightedSummary | WeightedStats, expected: dict[str, float] | None
) -> float:
    if expected is None:
        return 0.0 if summary.mean is None and summary.total_weight == 0.0 else 1.0
    worst = 0.0
    for key in ("total_weight", "mean", "variance"):
        actual = getattr(summary, key)
        worst = max(worst, relative_error(actual, expected[key]))
    worst = max(worst, relative_error(summary.minimum, expected["minimum"]))
    worst = max(worst, relative_error(summary.maximum, expected["maximum"]))
    return worst


def chunk(records: list[tuple[float, float]], size: int) -> list[list[tuple[float, float]]]:
    return [records[i : i + size] for i in range(0, len(records), size)]


def percentile(samples_ms: list[float], probability: float) -> float:
    ordered = sorted(samples_ms)
    index = min(len(ordered) - 1, max(0, math.ceil(probability * len(ordered)) - 1))
    return ordered[index]


def latency_report(
    name: str, batch_size: int, repeats: int, warmup: int, runner: object
) -> dict[str, object]:
    samples: list[float] = []
    for _ in range(warmup):
        runner()
    for _ in range(repeats):
        start = time.perf_counter()
        runner()
        samples.append((time.perf_counter() - start) * 1000.0)
    p99 = percentile(samples, 0.99)
    maximum = max(samples)
    return {
        "batch_size": batch_size,
        "repeats": repeats,
        "warmup": warmup,
        "p50_ms": percentile(samples, 0.50),
        "p95_ms": percentile(samples, 0.95),
        "p99_ms": p99,
        "max_ms": maximum,
        "budget_ms": LATENCY_BUDGET_MS,
        "passed_p99": p99 < LATENCY_BUDGET_MS,
        "passed_max": maximum < LATENCY_BUDGET_MS,
    }


def build_scenarios() -> list[dict[str, object]]:
    scenarios: list[dict[str, object]] = []

    def add(name: str, error: float, **details: object) -> None:
        scenarios.append(
            {"scenario": name, "relative_error": error, "passed": error <= ERROR_LIMIT, **details}
        )

    # 1-4: random streams accumulated online and via chunk merges.
    for index, count in enumerate((120, 500, 1200, 3000)):
        records = make_records(count, seed=1000 + count)
        expected = reference_stats(records)
        stats = WeightedStats()
        for row, (value, weight) in enumerate(records):
            stats.update(value, weight, update_id=f"u{row}")
        online_error = stats_error(stats, expected)
        add(
            f"random-stream-{count}",
            online_error,
            records=count,
            chunks=0,
        )

        parts = chunk(records, max(17, count // (5 + index * 2)))
        summaries = [
            WeightedSummary.from_records(part, chunk_id=f"c{part_index}")
            for part_index, part in enumerate(parts)
        ]
        merged = WeightedSummary.merge_summaries(summaries)
        add(
            f"chunk-merge-{count}",
            stats_error(merged, expected),
            records=count,
            chunks=len(summaries),
        )

    # 9-10: empty stream and zero-weight-only stream.
    empty = WeightedStats()
    add("empty-stream", stats_error(empty, None), mean=empty.mean)
    zero_records = [(float(index), 0.0) for index in range(3)]
    zero_only = WeightedSummary.from_records(zero_records, chunk_id="z")
    add(
        "zero-weight-only",
        stats_error(zero_only, None),
        mean=zero_only.mean,
        zero_weight_count=zero_only.zero_weight_count,
    )

    # 11: zero weights mixed into a normal stream.
    mixed = make_records(400, seed=5150)
    mixed_records: list[tuple[float, float]] = []
    zero_records_count = 0
    for row, (value, weight) in enumerate(mixed):
        if row % 4 == 0:
            mixed_records.append((value, 0.0))
            zero_records_count += 1
        else:
            mixed_records.append((value, weight))
    mixed_summary = WeightedSummary.from_records(mixed_records, chunk_id="mix")
    add(
        "mixed-zero-weights",
        stats_error(mixed_summary, reference_stats(mixed_records)),
        zero_records=zero_records_count,
    )

    # 12-13: duplicate update ids at the stream level.
    base = make_records(500, seed=7777)
    dedup = WeightedStats()
    for row, (value, weight) in enumerate(base):
        dedup.update(value, weight, update_id=row)
    duplicate_updates = 0
    for row, (value, weight) in enumerate(base):
        for _ in range(3):
            if not dedup.update(value + 1000.0, weight * 7.0, update_id=row):
                duplicate_updates += 1
    add(
        "duplicate-update-ids",
        stats_error(dedup, reference_stats(base)),
        observation_count=dedup.observation_count,
        duplicate_update_count=duplicate_updates,
    )
    add("duplicate-update-count", 0.0 if duplicate_updates == 1500 else 1.0)

    # 14-15: duplicate chunk references through the class-level merge.
    parts = chunk(make_records(500, seed=6666), 63)
    summaries = [
        WeightedSummary.from_records(part, chunk_id=part_index)
        for part_index, part in enumerate(parts)
    ]
    repeated_merged = WeightedSummary.merge_summaries(summaries + summaries)
    add(
        "duplicate-chunk-merge",
        stats_error(
            repeated_merged,
            reference_stats([row for part in parts for row in part]),
        ),
        input_chunk_references=len(summaries) * 2,
        unique_chunks=len(summaries),
        merged_observations=repeated_merged.observation_count,
    )
    add(
        "duplicate-chunk-count",
        0.0 if len(repeated_merged.merged_chunk_ids) == len(summaries) else 1.0,
    )

    # 16-17: repeated merges through the streaming builder.
    builder = WeightedStats()
    first = builder.merge_many(summaries)
    second = builder.merge_many(summaries)
    add(
        "repeated-builder-chunk-merge",
        0.0 if second == 0 and first == len(summaries) else 1.0,
        duplicate_chunk_count=first - second,
    )
    add(
        "repeated-builder-chunk-count",
        0.0 if builder.observation_count == 500 else 1.0,
    )

    # 18-21: extreme weight ratios, one dominant weight plus many tiny ones.
    for case_index, (huge, tiny) in enumerate(
        ((1e9, 1e-6), (1e12, 1e-6), (1e15, 1e-3), (1e18, 1e-9))
    ):
        extreme: list[tuple[float, float]] = [(1e6, huge)]
        extreme.extend((1.0, tiny) for _ in range(2000))
        stats = WeightedStats()
        for row, (value, weight) in enumerate(extreme):
            stats.update(value, weight, update_id=f"e{row}")
        add(
            f"extreme-weight-ratio-{case_index}",
            stats_error(stats, reference_stats(extreme)),
            dominant_weight=huge,
            tail_weight=tiny,
        )

    # 22-23: the same statistics must survive value scaling and translation.
    base_records = make_records(1000, seed=2401)
    for transform_name, scale, shift in (
        ("scale-translate", 1e6, 5000.0),
        ("down-scale", 1e-6, -250.0),
    ):
        transformed = [(scale * value + shift, weight) for value, weight in base_records]
        parts = chunk(transformed, 128)
        merged = WeightedSummary.merge_summaries(
            WeightedSummary.from_records(part, chunk_id=index)
            for index, part in enumerate(parts)
        )
        add(
            f"affine-{transform_name}",
            stats_error(merged, reference_stats(transformed)),
            scale=scale,
            shift=shift,
        )

    # 24-25: JSON dict summaries merge identically to in-memory objects.
    records = make_records(900, seed=9090)
    parts = chunk(records, 100)
    object_summaries = [
        WeightedSummary.from_records(part, chunk_id=index)
        for index, part in enumerate(parts)
    ]
    json_summaries = [
        WeightedSummary.from_dict(json.loads(json.dumps(item.to_dict())))
        for item in object_summaries
    ]
    object_merged = WeightedSummary.merge_summaries(object_summaries)
    json_merged = WeightedSummary.merge_summaries(json_summaries)
    add(
        "json-roundtrip-merge",
        max(
            relative_error(json_merged.mean, object_merged.mean),
            relative_error(json_merged.variance, object_merged.variance),
            relative_error(json_merged.total_weight, object_merged.total_weight),
        ),
        chunks=len(parts),
    )

    # 26: nested merge gives the same answer as one flat merge.
    half = len(object_summaries) // 2
    left = WeightedSummary.merge_summaries(object_summaries[:half])
    right = WeightedSummary.merge_summaries(object_summaries[half:])
    nested = WeightedSummary.merge_summaries([left, right])
    add(
        "nested-merge-equivalence",
        max(
            relative_error(nested.mean, object_merged.mean),
            relative_error(nested.variance, object_merged.variance),
        ),
        nesting_depth=2,
    )

    # 27-28: builder fed chunk-by-chunk equals a single monolithic summary.
    streaming_builder = WeightedStats()
    streaming_builder.merge_many(object_summaries)
    expected = reference_stats(records)
    add(
        "builder-stream-merge",
        stats_error(streaming_builder, expected),
        merged_chunks=len(object_summaries),
    )

    # 29: update_many with mapping records and explicit ids.
    mapped = WeightedStats()
    mapped.update_many(
        [
            {"value": value, "weight": weight, "update_id": row}
            for row, (value, weight) in enumerate(records[:300])
        ]
    )
    mapped.update_many(
        [
            {"value": value, "weight": weight, "update_id": row}
            for row, (value, weight) in enumerate(records[:300])
        ]
    )
    add(
        "mapping-records-dedup",
        stats_error(mapped, reference_stats(records[:300])),
        observation_count=mapped.observation_count,
    )

    # 30: snapshot taken mid-stream stays consistent after more updates.
    snapshot_records = make_records(600, seed=31337)
    growing = WeightedStats()
    for row, (value, weight) in enumerate(snapshot_records[:300]):
        growing.update(value, weight, update_id=row)
    snapshot = growing.snapshot(chunk_id="mid")
    for row, (value, weight) in enumerate(snapshot_records[300:], start=300):
        growing.update(value, weight, update_id=row)
    add(
        "mid-stream-snapshot",
        stats_error(snapshot, reference_stats(snapshot_records[:300])),
        snapshot_observations=snapshot.observation_count,
    )

    # A single observation must yield zero variance and that exact value.
    single = WeightedSummary.from_records([(42.5, 7.0)], chunk_id="single")
    add(
        "single-observation",
        stats_error(single, reference_stats([(42.5, 7.0)])),
        variance=single.variance,
        mean=single.mean,
    )

    # equal weights reduce to an ordinary arithmetic mean.
    equal = [(value, 1.0) for value, _ in make_records(800, seed=8080)]
    equal_summary = WeightedSummary.from_records(equal, chunk_id="equal")
    plain_mean = math.fsum(value for value, _ in equal) / len(equal)
    add(
        "equal-weights-arithmetic-mean",
        relative_error(equal_summary.mean, plain_mean),
        observations=len(equal),
    )

    return scenarios


def make_batch_summaries(size: int) -> list[WeightedSummary]:
    rng = random.Random(2718)
    batch: list[WeightedSummary] = []
    for index in range(size):
        records = [
            (rng.uniform(-1000.0, 1000.0), rng.uniform(0.01, 100.0))
            for _ in range(8)
        ]
        batch.append(WeightedSummary.from_records(records, chunk_id=index))
    return batch


def benchmark_latency() -> dict[str, object]:
    results: dict[str, object] = {}

    for batch_size, repeats, warmup in ((1024, 200, 20), (2048, 100, 10)):
        batch = make_batch_summaries(batch_size)
        report = latency_report(
            f"batch_{batch_size}_summary_objects",
            batch_size,
            repeats,
            warmup,
            lambda: WeightedSummary.merge_summaries(batch),
        )
        results[f"batch_{batch_size}_summary_objects"] = report

    batch = make_batch_summaries(1024)
    json_batch = [
        WeightedSummary.from_dict(json.loads(json.dumps(item.to_dict()))) for item in batch
    ]
    results["batch_1024_json_dicts"] = latency_report(
        "batch_1024_json_dicts",
        1024,
        100,
        10,
        lambda: WeightedSummary.merge_summaries(json_batch),
    )
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "artifacts" / "weighted_validation.json",
    )
    args = parser.parse_args()

    started = datetime.now(timezone.utc)
    started_perf = time.perf_counter()
    scenarios = build_scenarios()
    failures = [
        f"{item['scenario']}: relative_error={item['relative_error']}"
        for item in scenarios
        if not item["passed"]
    ]
    max_error = max(item["relative_error"] for item in scenarios)
    latency = benchmark_latency()
    latency_passed = all(
        report["passed_p99"] and report["passed_max"]
        for report in latency.values()
    )
    elapsed = time.perf_counter() - started_perf

    worst = sorted(scenarios, key=lambda item: item["relative_error"], reverse=True)[:12]
    payload = {
        "generated_at_utc": started.isoformat(),
        "finished_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": elapsed,
        "implementation": "weightedstats.WeightedStats / WeightedSummary.merge_summaries",
        "python": platform.python_version(),
        "platform": platform.platform(),
        "constraints": {
            "max_relative_error": ERROR_LIMIT,
            "batch_merge_latency_ms": LATENCY_BUDGET_MS,
            "duplicate_updates": "stable update_id or chunk_id is counted once",
        },
        "passed": not failures and max_error <= ERROR_LIMIT and latency_passed,
        "correctness": {
            "passed": not failures and max_error <= ERROR_LIMIT,
            "checks": len(scenarios),
            "scenario_count": len(scenarios),
            "max_relative_error": max_error,
            "required_limit": ERROR_LIMIT,
            "failures": failures,
            "worst_scenarios": worst,
        },
        "latency": latency,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({"passed": payload["passed"], "checks": len(scenarios),
                      "max_relative_error": max_error, "latency_passed": latency_passed},
                     indent=2))
    return 0 if payload["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
