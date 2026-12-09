#!/usr/bin/env python3
"""Benchmark harness for the sse_resume library.

Simulates reconnect storms against an in-memory event log and checks:

* correctness: every event consumed exactly once, in order
* reconnect latency: p90 must stay under 2000 ms
* recovery traffic: wire bytes <= 1.2x the missing content bytes

Writes the full report to ``artifacts/benchmark.json``.
"""

from __future__ import annotations

import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sse_resume import (  # noqa: E402
    EventLog,
    ResumeClient,
    SimulatedLink,
    SSEDecoder,
    TrafficMeter,
    encode_comment,
    encode_event,
)

SCENARIOS = 90
EVENTS_PER_LOG = 300
PAYLOAD_BYTES = 256
RECONNECT_P90_LIMIT_MS = 2000.0
TRAFFIC_LIMIT = 1.2
THROUGHPUT_EVENTS = 20000
OVERHEAD_CYCLES = 2000
HEARTBEAT = encode_comment("ka")

ARTIFACTS = Path(__file__).resolve().parent.parent / "artifacts"


def percentile(sorted_values, pct):
    """Interpolated percentile of an ascending-sorted sequence."""
    if not sorted_values:
        return 0.0
    rank = (len(sorted_values) - 1) * pct / 100.0
    low = int(rank)
    high = min(low + 1, len(sorted_values) - 1)
    frac = rank - low
    return sorted_values[low] * (1 - frac) + sorted_values[high] * frac


def build_log():
    log = EventLog()
    for i in range(EVENTS_PER_LOG):
        log.append(f"{i:08x}-" + "p" * (PAYLOAD_BYTES - 9))
    return log


def run_scenario(index, rng):
    """Connect, drop partway, reconnect with cursor, verify exactly-once."""
    log = build_log()
    gap = [1, 2, 3, 5, 8, 13, 21, 34, 55][index % 9]
    rtt_ms = rng.uniform(1.0, 120.0)
    if index % 10 == 9:
        rtt_ms = rng.uniform(150.0, 250.0)

    meter = TrafficMeter()
    client = ResumeClient()

    # Phase 1: consume everything except the last `gap` events, then drop.
    delivered = log.events[: EVENTS_PER_LOG - gap]
    head_cursor = delivered[-1].event_id
    head_wire = b"".join(
        encode_event(e.data, e.event_id, e.event_type) for e in delivered
    )
    for offset in range(0, len(head_wire), 7):
        client.ingest(head_wire[offset : offset + 7])

    # Phase 2: reconnect with Last-Event-ID; server replays only the gap.
    meter.reset()
    link = SimulatedLink(log, meter=meter, rtt_ms=rtt_ms, chunk_size=7)
    start = time.perf_counter()
    accepted = 0
    first = True
    for chunk in link.stream_from(client.last_event_id):
        if first:
            client.ingest(HEARTBEAT)  # server heartbeat ahead of the replay
            first = False
        accepted += len(client.ingest(chunk))
    latency_ms = (time.perf_counter() - start) * 1000.0

    missing = log.missing_after(head_cursor)
    missing_content_bytes = sum(len(e.data.encode("utf-8")) for e in missing)
    recovery_wire_bytes = meter.bytes_received + len(HEARTBEAT)
    traffic_ratio = recovery_wire_bytes / missing_content_bytes
    naive_ratio = len(log.encode_all()) / missing_content_bytes

    expected = [e.data for e in log.events]
    got = [e.data for e in client.received]
    correctness_ok = (
        got == expected
        and accepted == gap
        and client.duplicates_skipped == 0
    )
    meter_ok = meter.bytes_received == len(log.replay_from(head_cursor))

    return {
        "index": index,
        "gap": gap,
        "cursor": head_cursor,
        "rtt_injected_ms": round(rtt_ms, 3),
        "reconnect_latency_ms": latency_ms,
        "missing_content_bytes": missing_content_bytes,
        "recovery_wire_bytes": recovery_wire_bytes,
        "traffic_ratio": traffic_ratio,
        "naive_full_replay_ratio": naive_ratio,
        "meter_accounting_ok": meter_ok,
        "received_count": len(client.received),
        "duplicates_skipped": client.duplicates_skipped,
        "correctness_ok": correctness_ok,
    }


def run_throughput():
    """Decode a large stream in 64 KiB chunks; report events/s and MB/s."""
    frame = encode_event("t" * PAYLOAD_BYTES, "000001")
    stream = frame * THROUGHPUT_EVENTS
    decoder = SSEDecoder()
    start = time.perf_counter()
    count = 0
    for offset in range(0, len(stream), 65536):
        count += len(decoder.feed(stream[offset : offset + 65536]))
    elapsed = time.perf_counter() - start
    assert count == THROUGHPUT_EVENTS, count
    return {
        "events": count,
        "wire_bytes": len(stream),
        "elapsed_s": elapsed,
        "events_per_s": count / elapsed,
        "mb_per_s": len(stream) / elapsed / 1e6,
    }


def run_library_overhead():
    """Per-cycle cost of a fresh client consuming one framed event."""
    frame = encode_event("o" * PAYLOAD_BYTES, "000001")
    samples = []
    for _ in range(OVERHEAD_CYCLES):
        start = time.perf_counter()
        client = ResumeClient()
        for offset in range(0, len(frame), 7):
            client.ingest(frame[offset : offset + 7])
        client.finish()
        samples.append((time.perf_counter() - start) * 1000.0)
    samples.sort()
    return {
        "cycles": OVERHEAD_CYCLES,
        "p50_ms": percentile(samples, 50),
        "p90_ms": percentile(samples, 90),
        "p99_ms": percentile(samples, 99),
        "max_ms": samples[-1],
    }


def main():
    rng = random.Random(20261209)
    scenarios = [run_scenario(i, rng) for i in range(SCENARIOS)]

    latencies = sorted(s["reconnect_latency_ms"] for s in scenarios)
    ratios = [s["traffic_ratio"] for s in scenarios]
    total_recovery = sum(s["recovery_wire_bytes"] for s in scenarios)
    total_missing = sum(s["missing_content_bytes"] for s in scenarios)
    all_correct = all(s["correctness_ok"] for s in scenarios)
    all_metered = all(s["meter_accounting_ok"] for s in scenarios)

    slo = {
        "reconnect_p90_limit_ms": RECONNECT_P90_LIMIT_MS,
        "reconnect_latency_p50_ms": percentile(latencies, 50),
        "reconnect_latency_p90_ms": percentile(latencies, 90),
        "reconnect_latency_p99_ms": percentile(latencies, 99),
        "reconnect_latency_max_ms": latencies[-1],
        "reconnect_p90_pass": percentile(latencies, 90) <= RECONNECT_P90_LIMIT_MS,
        "traffic_ratio_max_per_scenario": max(ratios),
        "traffic_ratio_aggregate": total_recovery / total_missing,
        "traffic_limit": TRAFFIC_LIMIT,
        "traffic_pass": max(ratios) <= TRAFFIC_LIMIT
        and total_recovery / total_missing <= TRAFFIC_LIMIT,
        "correctness_pass": all_correct and all_metered,
        "all_scenarios_correct": all_correct,
        "duplicates_skipped_total": sum(s["duplicates_skipped"] for s in scenarios),
    }

    report = {
        "tool": "sse_resume benchmarks/run_benchmark.py",
        "config": {
            "scenarios": SCENARIOS,
            "events_per_log": EVENTS_PER_LOG,
            "payload_bytes": PAYLOAD_BYTES,
        },
        "slo": slo,
        "throughput": run_throughput(),
        "library_overhead": run_library_overhead(),
        "scenarios": scenarios,
    }
    report["passed"] = (
        slo["reconnect_p90_pass"] and slo["traffic_pass"] and slo["correctness_pass"]
    )

    ARTIFACTS.mkdir(exist_ok=True)
    out = ARTIFACTS / "benchmark.json"
    out.write_text(json.dumps(report, indent=2))
    print(f"scenarios: {len(scenarios)}  all_correct: {all_correct}")
    print(
        f"reconnect p50/p90/p99 ms: {slo['reconnect_latency_p50_ms']:.1f} / "
        f"{slo['reconnect_latency_p90_ms']:.1f} / {slo['reconnect_latency_p99_ms']:.1f}"
    )
    print(
        f"traffic ratio max/aggregate: {slo['traffic_ratio_max_per_scenario']:.4f} / "
        f"{slo['traffic_ratio_aggregate']:.4f} (limit {TRAFFIC_LIMIT})"
    )
    print(f"throughput: {report['throughput']['events_per_s']:.0f} events/s")
    print(f"passed: {report['passed']}  -> {out}")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
