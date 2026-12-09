"""Latency and bounded-memory acceptance benchmark.

Run with::

    python3 benchmarks/benchmark.py

The script exits non-zero if p95 exceeds 200 ms or parser-retained memory grows
materially with the number of already-completed multipart shards.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import statistics
import time
import tracemalloc
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from graphql_incremental import IncrementalParser
from tests.wire import encode_multipart

P95_LIMIT_MS = 200.0


def build_wire(patch_count: int) -> bytes:
    payloads = [
        {
            "data": {
                "person": {
                    "id": 1,
                    "name": "Luke",
                    "films": [{"title": "A New Hope"}],
                }
            },
            "pending": [
                {"id": 0, "path": ["person"], "label": "homeworld"},
                {"id": 1, "path": ["person", "films"], "label": "films"},
            ],
            "hasNext": True,
        }
    ]
    for index in range(patch_count):
        if index % 4 == 0:
            payloads.append(
                {
                    "incremental": [
                        {
                            "id": 1,
                            "items": [{"title": f"Film {index}"}],
                        }
                    ],
                    "hasNext": True,
                }
            )
        else:
            payloads.append(
                {
                    "incremental": [
                        {
                            "id": 0,
                            "data": {"counter": index},
                        }
                    ],
                    "hasNext": True,
                }
            )
    payloads.append(
        {
            "completed": [{"id": 0}, {"id": 1}],
            "hasNext": False,
        }
    )
    return encode_multipart(payloads)


def percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, math.ceil(len(ordered) * fraction) - 1))
    return ordered[index]


def parse_wire(wire: bytes) -> None:
    parser = IncrementalParser(boundary="graphql")
    view = memoryview(wire)
    step = 37
    for offset in range(0, len(wire), step):
        parser.feed(view[offset : offset + step])
    parser.finish()


def latency_benchmark(samples: int, patch_count: int) -> dict[str, float | int]:
    wire = build_wire(patch_count)
    for _ in range(5):
        parse_wire(wire)
    latencies: list[float] = []
    for _ in range(samples):
        started = time.perf_counter_ns()
        parse_wire(wire)
        latencies.append((time.perf_counter_ns() - started) / 1e6)
    return {
        "samples": samples,
        "patch_count": patch_count,
        "wire_bytes": len(wire),
        "p50_ms": round(statistics.median(latencies), 3),
        "p95_ms": round(percentile(latencies, 0.95), 3),
        "p99_ms": round(percentile(latencies, 0.99), 3),
        "max_ms": round(max(latencies), 3),
    }


def constant_output_parts(count: int):
    yield (
        b"--graphql\r\nContent-Type: application/json\r\n\r\n"
        b'{"data":{"value":0},"hasNext":true}\r\n'
    )
    for index in range(count):
        yield (
            b"--graphql\r\n\r\n"
            b'{"incremental":[{"path":["value"],"label":"stable",'
            b'"data":{"value":%d}}],"hasNext":true}\r\n' % index
        )
    yield b"--graphql\r\n\r\n{\"hasNext\":false}\r\n--graphql--\r\n"


def memory_peak(count: int) -> dict[str, float | int]:
    gc.collect()
    parser = IncrementalParser(boundary="graphql")
    tracemalloc.start()
    base, _ = tracemalloc.get_traced_memory()
    for part in constant_output_parts(count):
        parser.feed(part)
    parser.finish()
    current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return {
        "parts": count + 2,
        "current_bytes": current - base,
        "peak_bytes": peak - base,
        "final_value": parser.data["value"],
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", type=int, default=200)
    parser.add_argument("--patches", type=int, default=40)
    args = parser.parse_args()

    latency = latency_benchmark(args.samples, args.patches)
    small = memory_peak(2_000)
    large = memory_peak(20_000)
    growth = large["peak_bytes"] - small["peak_bytes"]
    retained_growth = large["current_bytes"] - small["current_bytes"]
    growth_per_part = growth / max(1, large["parts"] - small["parts"])
    report = {
        "latency": latency,
        "memory": {"small": small, "large": large},
        "memory_growth_bytes": growth,
        "retained_memory_growth_bytes": retained_growth,
        "memory_growth_bytes_per_completed_part": round(growth_per_part, 3),
        "p95_limit_ms": P95_LIMIT_MS,
        "p95_pass": latency["p95_ms"] < P95_LIMIT_MS,
        "memory_pass": growth < 256 * 1024 and retained_growth < 64 * 1024,
    }
    report["pass"] = report["p95_pass"] and report["memory_pass"]

    output = Path(__file__).resolve().parent.parent / "artifacts" / "benchmark.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
