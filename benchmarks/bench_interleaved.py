"""Benchmark the 95%-under-150-ms interleaved assembly requirement."""

from __future__ import annotations

import argparse
import statistics
import time
from typing import Iterable

from benchmarks.workload import Finish, make_calls, make_events
from toolstream import Fragment, ToolCallAssembler


def assemble(events: Iterable[Fragment | Finish]) -> tuple[int, dict]:
    assembler = ToolCallAssembler()
    calls = []
    for event in events:
        if isinstance(event, Fragment):
            assembler.feed_fragment(event)
        else:
            calls.append(assembler.finish(event[1]))
    return len(calls), {call.slot: call.id for call in calls}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rounds", type=int, default=100)
    parser.add_argument("--calls-per-round", type=int, default=8)
    parser.add_argument("--threshold-ms", type=float, default=150.0)
    parser.add_argument("--required-under", type=int, default=95)
    args = parser.parse_args()

    prepared = []
    expected_ids = {}
    for round_no in range(args.rounds):
        calls = make_calls(args.calls_per_round, round_no)
        expected_ids[round_no] = {call.slot: call.id for call in calls}
        prepared.append(make_events(calls, seed=round_no))

    timings: list[float] = []
    for round_no, events in enumerate(prepared):
        started = time.perf_counter_ns()
        count, ids = assemble(events)
        elapsed_ms = (time.perf_counter_ns() - started) / 1_000_000
        timings.append(elapsed_ms)
        if count != args.calls_per_round or ids != expected_ids[round_no]:
            raise SystemExit(f"round {round_no}: assembled calls do not match")

    under = sum(value < args.threshold_ms for value in timings)
    ordered = sorted(timings)
    p95 = ordered[max(0, int(len(ordered) * 0.95) - 1)]
    print(f"rounds={args.rounds} calls_per_round={args.calls_per_round}")
    print(
        f"under_{args.threshold_ms:g}ms={under}/{args.rounds} "
        f"(required {args.required_under})"
    )
    print(
        f"min={ordered[0]:.3f}ms p50={statistics.median(ordered):.3f}ms "
        f"p95={p95:.3f}ms max={ordered[-1]:.3f}ms"
    )
    return 0 if under >= args.required_under else 1


if __name__ == "__main__":
    raise SystemExit(main())
