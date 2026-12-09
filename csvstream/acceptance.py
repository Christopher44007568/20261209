"""Reproducible checks for correctness, throughput and bounded memory."""

from __future__ import annotations

import gc
import json
import tempfile
import time
import tracemalloc
from pathlib import Path

from .parser import CSVParser, iter_bytes, iter_file, iter_string, parse_csv

SPEEDUP_TARGET = 1.5
MEMORY_DELTA_LIMIT = 1024 * 1024
MEMORY_PEAK_LIMIT = 8 * 1024 * 1024

SAMPLE = (
    "id,text,empty\r\n"
    '1,"line one\r\nline two","say ""hi""",\r\n'
    "2,,,\r\n"
    '"",,tail,\r\n'
)
SAMPLE_EXPECTED = [
    ["id", "text", "empty"],
    ["1", "line one\r\nline two", 'say "hi"', ""],
    ["2", "", "", ""],
    ["", "", "tail", ""],
]

_BENCH_LINE = 'a,b,c,"d, e","f""g",,h\n'


def _check_streaming_consistency() -> dict[str, object]:
    expected = parse_csv(SAMPLE)
    text_ok = expected == SAMPLE_EXPECTED
    for size in range(1, len(SAMPLE) + 1):
        text_ok = text_ok and list(
            iter_string(SAMPLE, chunk_size=size)
        ) == expected

    encoded = SAMPLE.encode("utf-8")
    bytes_ok = True
    for size in range(1, len(encoded) + 1):
        chunks = (
            encoded[offset : offset + size]
            for offset in range(0, len(encoded), size)
        )
        bytes_ok = bytes_ok and list(iter_bytes(chunks)) == expected

    parser = CSVParser()
    pushed: list[list[str]] = []
    for char in SAMPLE:
        pushed.extend(parser.feed(char))
    pushed.extend(parser.close())
    push_ok = pushed == expected
    return {
        "whole": expected,
        "text_chunks_match": text_ok,
        "byte_chunks_match": bytes_ok,
        "push_parser_match": push_ok,
    }


def _best_time(operation, repeats: int = 3) -> float:
    samples = []
    for _ in range(repeats):
        gc.collect()
        started = time.perf_counter()
        operation()
        samples.append(time.perf_counter() - started)
    return min(samples)


def _measure_throughput() -> dict[str, object]:
    data = _BENCH_LINE * 400_000
    warmup = _BENCH_LINE * 20_000
    eager_count = len(parse_csv(warmup))
    stream_count = sum(1 for _ in iter_string(warmup, chunk_size=65_536))
    if eager_count != stream_count:
        raise AssertionError("warm-up record counts differ")

    eager_rows = parse_csv(data)
    streamed_count = sum(
        1 for _ in iter_string(data, chunk_size=65_536)
    )
    if len(eager_rows) != streamed_count:
        raise AssertionError("record counts differ during throughput test")
    del eager_rows
    gc.collect()

    eager_seconds = _best_time(lambda: parse_csv(data))
    stream_seconds = _best_time(
        lambda: sum(1 for _ in iter_string(data, chunk_size=65_536))
    )
    size_mb = len(data) / 1_000_000
    eager_mbps = size_mb / eager_seconds
    stream_mbps = size_mb / stream_seconds
    speedup = stream_mbps / eager_mbps
    return {
        "bytes": len(data),
        "records": streamed_count,
        "eager_mbps": eager_mbps,
        "stream_mbps": stream_mbps,
        "speedup": speedup,
        "improvement_pct": (speedup - 1.0) * 100.0,
    }


def _write_bench_file(path: Path, rows: int) -> None:
    line = _BENCH_LINE.encode("ascii")
    block = line * 10_000
    with path.open("wb") as handle:
        full_blocks, remainder = divmod(rows, 10_000)
        for _ in range(full_blocks):
            handle.write(block)
        handle.write(line * remainder)


def _measure_file_peak(
    directory: Path, rows: int
) -> tuple[int, int, int]:
    path = directory / f"rows-{rows}.csv"
    _write_bench_file(path, rows)
    tracemalloc.start()
    count = sum(1 for _ in iter_file(path, chunk_size=65_536))
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return len(_BENCH_LINE) * rows, count, peak


def _measure_bounded_memory() -> dict[str, object]:
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        small_bytes, small_count, small_peak = _measure_file_peak(
            root, 100_000
        )
        large_bytes, large_count, large_peak = _measure_file_peak(
            root, 1_000_000
        )
    return {
        "small_bytes": small_bytes,
        "large_bytes": large_bytes,
        "small_records": small_count,
        "large_records": large_count,
        "small_peak_bytes": small_peak,
        "large_peak_bytes": large_peak,
        "peak_delta_bytes": abs(large_peak - small_peak),
    }


def run_acceptance() -> dict[str, object]:
    """Run all checks and return metrics suitable for JSON output."""

    consistency = _check_streaming_consistency()
    throughput = _measure_throughput()
    memory = _measure_bounded_memory()

    consistency_ok = all(
        bool(consistency[key])
        for key in (
            "text_chunks_match",
            "byte_chunks_match",
            "push_parser_match",
        )
    )
    checks = {
        "output_matches_whole_file": consistency_ok,
        "throughput_improved_50pct": (
            float(throughput["speedup"]) >= SPEEDUP_TARGET
        ),
        "peak_within_8_mib": (
            int(memory["large_peak_bytes"]) <= MEMORY_PEAK_LIMIT
        ),
        "peak_independent_of_file_size": (
            int(memory["peak_delta_bytes"]) <= MEMORY_DELTA_LIMIT
        ),
    }
    return {
        "consistency": consistency,
        "throughput": throughput,
        "memory": memory,
        "checks": checks,
        "passed": all(checks.values()),
    }


def format_report(result: dict[str, object]) -> str:
    """Render a compact human-readable acceptance report."""

    checks = result["checks"]
    throughput = result["throughput"]
    memory = result["memory"]
    lines = []
    for name, passed in checks.items():
        status = "PASS" if passed else "FAIL"
        lines.append(f"{status} {name}")
    lines.append(
        "throughput: "
        f"{float(throughput['eager_mbps']):.1f} -> "
        f"{float(throughput['stream_mbps']):.1f} MB/s "
        f"(+{float(throughput['improvement_pct']):.1f}%)"
    )
    lines.append(
        "peak memory: "
        f"{int(memory['small_peak_bytes']) / 1024:.0f} KB -> "
        f"{int(memory['large_peak_bytes']) / 1024:.0f} KB"
    )
    lines.append(json.dumps(result["checks"], ensure_ascii=False))
    return "\n".join(lines)
