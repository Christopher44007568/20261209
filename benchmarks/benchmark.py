"""Throughput and bounded-memory benchmark for the chunked decoder.

The configuration mirrors the project acceptance target: a 64 MiB payload
carried in 4 KiB chunks, read through 8 KiB wire slices, must decode at least
three times as fast as the 100 MiB/s reference input rate while keeping parser
scratch memory below 64 KiB.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import time
import tracemalloc

from http_chunked import ChunkedDecoder, encode

PAYLOAD_MIB = 64
MEMORY_MIB = 16
CHUNK_PAYLOAD_BYTES = 4096
READ_SIZE_BYTES = 8192
ITERATIONS = 5
REFERENCE_INPUT_RATE_MIB_S = 100.0
REQUIRED_MULTIPLE = 3.0
MEMORY_LIMIT_BYTES = 64 * 1024


def build_wire() -> tuple[bytes, bytes]:
    payload = bytes(
        (index * 31 + index // 251) & 0xFF for index in range(PAYLOAD_MIB << 20)
    )
    wire = encode(
        payload,
        CHUNK_PAYLOAD_BYTES,
        trailers=[(b"ETag", b"benchmark"), (b"X-Stream", b"chunked")],
    )
    return payload, wire


def decode_stream(wire: bytes) -> tuple[bytes, int, int]:
    decoder = ChunkedDecoder()
    digest = hashlib.sha256()
    chunk_count = 0
    for offset in range(0, len(wire), READ_SIZE_BYTES):
        output = decoder.feed(wire[offset : offset + READ_SIZE_BYTES])
        if output:
            digest.update(output)
            chunk_count += 1
    decoder.finish()
    return digest.digest(), chunk_count, len(decoder.trailers)


def measure_throughput(wire: bytes, payload: bytes) -> dict[str, object]:
    expected = hashlib.sha256(payload).digest()
    durations = []
    for _ in range(ITERATIONS):
        gc.collect()
        started = time.perf_counter()
        digest, chunk_count, trailer_count = decode_stream(wire)
        durations.append(time.perf_counter() - started)
        assert digest == expected
    durations.sort()
    median = durations[len(durations) // 2]
    best = min(durations)
    payload_bytes = len(payload)
    return {
        "iterations": ITERATIONS,
        "read_size_bytes": READ_SIZE_BYTES,
        "wire_bytes": len(wire),
        "payload_bytes": payload_bytes,
        "median_seconds": median,
        "best_seconds": best,
        "decode_rate_mib_s": (payload_bytes / (1024 * 1024)) / median,
        "hash_matches_payload": digest == expected,
        "trailer_count": trailer_count,
        "chunk_count": chunk_count,
    }


def measure_memory() -> dict[str, object]:
    sample_payload = bytes(
        (index * 17 + 3) & 0xFF for index in range(MEMORY_MIB << 20)
    )
    wire = encode(sample_payload, CHUNK_PAYLOAD_BYTES)
    gc.collect()
    tracemalloc.start()
    try:
        digest, _, _ = decode_stream(wire)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return {
        "decode_payload_bytes": len(sample_payload),
        "peak_traced_bytes": peak,
        "limit_bytes": MEMORY_LIMIT_BYTES,
        "limit_ok": peak <= MEMORY_LIMIT_BYTES,
        "process_max_rss_kib": _read_rss_kib(),
        "hash_matches_payload": digest
        == hashlib.sha256(sample_payload).digest(),
    }


def _read_rss_kib() -> int:
    try:
        with open("/proc/self/status", encoding="ascii") as handle:
            for line in handle:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1])
    except OSError:
        pass
    return 0


def run() -> dict[str, object]:
    payload, wire = build_wire()
    throughput = measure_throughput(wire, payload)
    memory = measure_memory()
    required_rate = REFERENCE_INPUT_RATE_MIB_S * REQUIRED_MULTIPLE
    rate = float(throughput["decode_rate_mib_s"])
    speedup = rate / REFERENCE_INPUT_RATE_MIB_S
    acceptance = {
        "payload_hash_ok": bool(throughput["hash_matches_payload"]),
        "speedup_vs_reference_input": speedup,
        "required_speedup": REQUIRED_MULTIPLE,
        "throughput_ok": rate >= required_rate,
        "memory_ok": bool(memory["limit_ok"]),
        "passed": (
            throughput["hash_matches_payload"]
            and rate >= required_rate
            and memory["limit_ok"]
        ),
        "expected_payload_sha256": hashlib.sha256(payload).hexdigest(),
    }
    return {
        "tool": "http_chunked/benchmarks/benchmark.py",
        "date": time.strftime("%Y-%m-%d"),
        "environment": {
            "python": ".".join(map(str, __import__("sys").version_info[:3])),
            "platform": "linux",
        },
        "config": {
            "payload_mib": PAYLOAD_MIB,
            "memory_mib": MEMORY_MIB,
            "chunk_payload_bytes": CHUNK_PAYLOAD_BYTES,
            "read_size_bytes": READ_SIZE_BYTES,
            "iterations": ITERATIONS,
            "reference_input_rate_mib_s": REFERENCE_INPUT_RATE_MIB_S,
            "required_multiple": REQUIRED_MULTIPLE,
            "required_decode_rate_mib_s": required_rate,
        },
        "throughput": throughput,
        "memory": memory,
        "acceptance": acceptance,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--json", action="store_true", help="emit the raw JSON report"
    )
    args = parser.parse_args()
    report = run()
    if args.json:
        print(json.dumps(report, indent=2))
        return 0 if report["acceptance"]["passed"] else 1
    acceptance = report["acceptance"]
    throughput = report["throughput"]
    memory = report["memory"]
    for name, ok in (
        ("payload_hash", acceptance["payload_hash_ok"]),
        ("throughput", acceptance["throughput_ok"]),
        ("memory", acceptance["memory_ok"]),
    ):
        print(f"{'PASS' if ok else 'FAIL'} {name}")
    print(
        "decode rate: "
        f"{throughput['decode_rate_mib_s']:.1f} MiB/s "
        f"(speedup x{acceptance['speedup_vs_reference_input']:.2f}, "
        f"target x{REQUIRED_MULTIPLE:.1f})"
    )
    print(
        f"peak parser memory: {memory['peak_traced_bytes']} B "
        f"(limit {MEMORY_LIMIT_BYTES} B)"
    )
    return 0 if acceptance["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
