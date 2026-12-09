"""Reproducible acceptance checks for the stated streaming constraints."""

from __future__ import annotations

import random
import time
from decimal import Context, Decimal, ROUND_HALF_EVEN

from gradnorm.streaming import StreamingGradientNorm

REL_ERROR_LIMIT = 1e-8
LATENCY_LIMIT_MS = 5.0
STATE_LIMIT_BYTES = 64 * 1024

_REFERENCE = Context(
    prec=80,
    rounding=ROUND_HALF_EVEN,
    Emin=-999_999,
    Emax=999_999,
    traps=[],
)


def _relative_error(actual: float, expected: float) -> float:
    if expected == 0.0:
        return abs(actual)
    return abs(actual - expected) / abs(expected)


def _exact_sumsq(values: list[float]) -> Decimal:
    total = Decimal(0)
    for value in values:
        number = Decimal.from_float(value)
        total = _REFERENCE.add(total, _REFERENCE.multiply(number, number))
    return total


def run_acceptance() -> dict[str, object]:
    rng = random.Random(20261209)
    values = [rng.uniform(-3.0, 3.0) for _ in range(60_000)]
    shard_count = 16
    global_stream = StreamingGradientNorm()
    shard_streams = [StreamingGradientNorm() for _ in range(shard_count)]

    start = 0
    window_lengths = [7, 31, 127, 509, 1021, 4093, 8191, 12_345, 17_689, 15_987]
    for length in window_lengths:
        chunk = values[start:start + length]
        global_stream.update(chunk)
        for offset, value in enumerate(chunk):
            shard_streams[offset % shard_count].update([value])
        global_stream.advance_window()
        for shard in shard_streams:
            shard.advance_window()
        start += length
    if start != len(values):
        raise AssertionError(f"window partition consumed {start} of {len(values)}")

    exact = _exact_sumsq(values)
    exact_norm = float(_REFERENCE.sqrt(exact))
    relative_error = _relative_error(global_stream.total_norm, exact_norm)

    combined = StreamingGradientNorm.combine(shard_streams)
    merge_error = _relative_error(combined.total_norm, global_stream.total_norm)

    timing_stream = StreamingGradientNorm()
    timing_stream.update([1.0, 2.0, 3.0])
    for _ in range(20):
        timing_stream.advance_window()
        timing_stream.update([1.0, 2.0, 3.0])
    latencies_ms = []
    for _ in range(1000):
        started = time.perf_counter_ns()
        timing_stream.advance_window()
        latencies_ms.append((time.perf_counter_ns() - started) / 1_000_000)
        timing_stream.update([1.0, 2.0, 3.0])
    ordered = sorted(latencies_ms)
    p99_ms = ordered[int(len(ordered) * 0.99) - 1]
    max_ms = ordered[-1]
    state_bytes = global_stream.state_bytes()

    reset_stream = StreamingGradientNorm()
    reset_stream.update(values[:1000])
    reset_stream.update_sum_squares(1e300, shard="large")
    reset_stream.advance_window()
    reset_stream.reset()
    reset_ok = all(
        value == 0
        for value in (
            reset_stream.current_norm,
            reset_stream.last_norm,
            reset_stream.total_norm,
            reset_stream.global_norm,
            reset_stream.window_count,
        )
    )
    reset_ok = reset_ok and all(
        reset_stream.state_dict()[key]["sum_squares"] == "0"
        for key in ("current", "total")
    )

    checks = {
        "relative_error": relative_error <= REL_ERROR_LIMIT,
        "shard_merge": merge_error <= REL_ERROR_LIMIT,
        "reset_zero_residue": reset_ok,
        "advance_p99": p99_ms < LATENCY_LIMIT_MS,
        "advance_max": max_ms < LATENCY_LIMIT_MS,
        "state_memory": state_bytes <= STATE_LIMIT_BYTES,
    }
    return {
        "relative_error": relative_error,
        "merge_error": merge_error,
        "reset_ok": reset_ok,
        "p99_ms": p99_ms,
        "max_ms": max_ms,
        "state_bytes": state_bytes,
        "checks": checks,
        "passed": all(checks.values()),
    }


def main() -> int:
    report = run_acceptance()
    print(
        "relative_error={relative_error:.3e}  "
        "shard_merge_error={merge_error:.3e}  "
        "reset_ok={reset_ok}".format(**report)
    )
    print(
        "advance_p99={p99_ms:.3f} ms  advance_max={max_ms:.3f} ms  "
        "state_bytes={state_bytes} / {limit}".format(
            limit=STATE_LIMIT_BYTES, **report
        )
    )
    for name, passed in report["checks"].items():
        print(f"{name}: {'PASS' if passed else 'FAIL'}")
    print("acceptance:", "PASS" if report["passed"] else "FAIL")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
