"""Reproducible checks for boundary stability, errors and bounded memory."""

from __future__ import annotations

import gc
import hashlib
import os
import time
import tracemalloc

from .decoder import (
    ChunkedDecodeError,
    ChunkedDecoder,
    TruncatedStream,
)
from .encoder import encode

REFERENCE_INPUT_RATE_MIB_S = 100.0
REQUIRED_MULTIPLE = 3.0
MEMORY_LIMIT_BYTES = 64 * 1024

SAMPLE = (
    b"a;ext=v\r\n0123456789\r\n"
    b"7\r\nabcdefg\r\n"
    b"0\r\nETag: v1\r\nX-Note: spaced  \r\n\r\n"
)
SAMPLE_PAYLOAD = b"0123456789abcdefg"
SAMPLE_TRAILERS = [(b"ETag", b"v1"), (b"X-Note", b"spaced")]

MALFORMED = [
    b"z\r\nabcd\r\n0\r\n\r\n",
    b"5\r\nhelloX\n0\r\n\r\n",
    b"5\nhello\r\n0\r\n\r\n",
    b"3\r\nab\r\n0\r\nbad-trailer\r\n\r\n",
]


def _run(wire: bytes, split_size: int) -> tuple[bytes, type[BaseException] | None]:
    decoder = ChunkedDecoder()
    output = bytearray()
    error: type[BaseException] | None = None
    try:
        for offset in range(0, len(wire), split_size):
            output.extend(decoder.feed(wire[offset : offset + split_size]))
        decoder.finish()
    except ChunkedDecodeError as exc:
        error = type(exc)
    return bytes(output), error


def check_boundary_stability() -> dict[str, object]:
    reference_output, reference_error = _run(SAMPLE, len(SAMPLE))
    split_results = {
        size: _run(SAMPLE, size) for size in range(1, len(SAMPLE) + 1)
    }
    stable = all(
        result == (reference_output, reference_error)
        for result in split_results.values()
    )
    return {
        "payload_ok": reference_output == SAMPLE_PAYLOAD,
        "trailers_ok": decode_then_trailers() == SAMPLE_TRAILERS,
        "all_splits_stable": stable,
        "split_points_checked": len(split_results),
    }


def decode_then_trailers() -> list[tuple[bytes, bytes]]:
    decoder = ChunkedDecoder()
    decoder.feed(SAMPLE)
    decoder.finish()
    return decoder.trailers


def check_error_stability() -> dict[str, object]:
    details = {}
    stable = True
    for wire in MALFORMED:
        reference = _run(wire, len(wire))[1]
        per_split = {size: _run(wire, size) for size in range(1, len(wire) + 1)}
        ok = all(result[1] == reference for result in per_split.values())
        stable = stable and ok
        details[wire.decode("latin1")] = {
            "error": reference.__name__ if reference else None,
            "stable_across_splits": ok,
        }

    truncated_wire = b"9\r\nshort\r\n0\r\n\r\n"
    truncated_outputs = {
        _run(truncated_wire, size)
        for size in range(1, len(truncated_wire) + 1)
    }
    truncation_ok = truncated_outputs == {(b"short\r\n0", TruncatedStream)}
    return {
        "structural_errors_stable": stable,
        "truncation_uniform": truncation_ok,
        "cases": details,
    }


def _drain(wire: bytes, read_size: int) -> bytes:
    decoder = ChunkedDecoder()
    digest = hashlib.sha256()
    for offset in range(0, len(wire), read_size):
        digest.update(decoder.feed(wire[offset : offset + read_size]))
    decoder.finish()
    return digest.digest()


def check_throughput() -> dict[str, object]:
    payload = os.urandom(4 * 1024 * 1024)
    wire = encode(payload, 4096)
    expected = hashlib.sha256(payload).digest()
    gc.collect()
    started = time.perf_counter()
    digest = _drain(wire, 8192)
    elapsed = time.perf_counter() - started
    rate_mib_s = (len(payload) / (1024 * 1024)) / elapsed
    return {
        "hash_ok": digest == expected,
        "decode_rate_mib_s": rate_mib_s,
        "speedup": rate_mib_s / REFERENCE_INPUT_RATE_MIB_S,
        "required_speedup": REQUIRED_MULTIPLE,
        "throughput_ok": rate_mib_s
        >= REFERENCE_INPUT_RATE_MIB_S * REQUIRED_MULTIPLE,
    }


def check_memory() -> dict[str, object]:
    payload = os.urandom(16 * 1024 * 1024)
    wire = encode(payload, 4096)
    gc.collect()
    tracemalloc.start()
    try:
        _drain(wire, 8192)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return {
        "peak_traced_bytes": peak,
        "limit_bytes": MEMORY_LIMIT_BYTES,
        "memory_ok": peak <= MEMORY_LIMIT_BYTES,
    }


def run_acceptance() -> dict[str, object]:
    boundary = check_boundary_stability()
    errors = check_error_stability()
    throughput = check_throughput()
    memory = check_memory()
    passed = (
        boundary["payload_ok"]
        and boundary["trailers_ok"]
        and boundary["all_splits_stable"]
        and errors["structural_errors_stable"]
        and errors["truncation_uniform"]
        and throughput["throughput_ok"]
        and throughput["hash_ok"]
        and memory["memory_ok"]
    )
    return {
        "boundary": boundary,
        "errors": errors,
        "throughput": throughput,
        "memory": memory,
        "passed": passed,
    }


def format_report(report: dict[str, object]) -> str:
    boundary = report["boundary"]
    errors = report["errors"]
    throughput = report["throughput"]
    memory = report["memory"]
    lines = [
        f"PASS payload_reassembly" if boundary["payload_ok"]
        else "FAIL payload_reassembly",
        f"PASS trailer_fields" if boundary["trailers_ok"]
        else "FAIL trailer_fields",
        f"PASS split_boundary_stability[{boundary['split_points_checked']}]"
        if boundary["all_splits_stable"]
        else "FAIL split_boundary_stability",
        f"PASS error_state_stability"
        if errors["structural_errors_stable"]
        and errors["truncation_uniform"]
        else "FAIL error_state_stability",
        f"PASS throughput_x{throughput['speedup']:.2f}"
        if throughput["throughput_ok"]
        else f"FAIL throughput_x{throughput['speedup']:.2f}",
        f"PASS parser_memory_{memory['peak_traced_bytes']}B"
        if memory["memory_ok"]
        else f"FAIL parser_memory_{memory['peak_traced_bytes']}B",
        f"decode rate: {throughput['decode_rate_mib_s']:.1f} MiB/s",
        f"peak parser memory: {memory['peak_traced_bytes']} B "
        f"(limit {MEMORY_LIMIT_BYTES} B)",
    ]
    return "\n".join(lines)
