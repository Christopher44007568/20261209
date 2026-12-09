"""Throughput and memory benchmark for the batched beam-search executor.

Run with::

    python3 benchmarks/bench.py

The benchmark drives the same deterministic workload through the
single-request ``BaselineBeamSearch`` and the batched ``BatchBeamSearch``,
then asserts the acceptance targets: throughput >= 1.8x the baseline and
peak Python memory <= 1.25x the baseline peak.  It exits non-zero on a miss.
"""

from __future__ import annotations

import gc
import pathlib
import sys
import time
import tracemalloc

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from batch_beam import (
    BaselineBeamSearch,
    BatchBeamSearch,
    Request,
    ToyLanguageModelScorer,
)

N_REQUESTS = 32
VOCAB = 24
BEAM_WIDTH = 4
MAX_NEW_TOKENS = 10
REPEATS = 7

SPEEDUP_TARGET = 1.8
MEMORY_TARGET = 1.25


def build_workload() -> list[Request]:
    return [
        Request(
            request_id=N_REQUESTS - index,
            prompt=(index % VOCAB, (index * 3) % VOCAB, 7),
            beam_width=BEAM_WIDTH,
            max_new_tokens=MAX_NEW_TOKENS,
            eos_token_id=0,
        )
        for index in range(N_REQUESTS)
    ]


def time_run(factory, requests: list[Request], repeats: int) -> float:
    timings: list[float] = []
    for _ in range(repeats):
        runner = factory()
        gc.collect()
        start = time.perf_counter()
        results = runner.run_all(requests)
        timings.append(time.perf_counter() - start)
        assert len(results) == N_REQUESTS
    return min(timings)


def measure_peak(factory, requests: list[Request]) -> int:
    gc.collect()
    tracemalloc.start()
    factory().run_all(requests)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return peak


def main() -> int:
    requests = build_workload()

    baseline_time = time_run(
        lambda: BaselineBeamSearch(ToyLanguageModelScorer(VOCAB)),
        requests,
        REPEATS,
    )
    batch_time = time_run(
        lambda: BatchBeamSearch(ToyLanguageModelScorer(VOCAB)),
        requests,
        REPEATS,
    )
    baseline_peak = measure_peak(
        lambda: BaselineBeamSearch(ToyLanguageModelScorer(VOCAB)), requests
    )
    batch_peak = measure_peak(
        lambda: BatchBeamSearch(ToyLanguageModelScorer(VOCAB)), requests
    )

    speedup = baseline_time / batch_time
    memory_ratio = batch_peak / baseline_peak
    baseline_rps = N_REQUESTS / baseline_time
    batch_rps = N_REQUESTS / batch_time

    print(
        "workload: "
        f"{N_REQUESTS} requests, beam_width={BEAM_WIDTH}, "
        f"max_new_tokens={MAX_NEW_TOKENS}, vocab={VOCAB}"
    )
    print(
        f"baseline: {baseline_time * 1000:8.2f} ms  "
        f"({baseline_rps:7.1f} req/s)  peak={baseline_peak / 1024:7.1f} KiB"
    )
    print(
        f"batch:    {batch_time * 1000:8.2f} ms  "
        f"({batch_rps:7.1f} req/s)  peak={batch_peak / 1024:7.1f} KiB"
    )
    print(f"throughput speedup : {speedup:.2f}x  (target >= {SPEEDUP_TARGET}x)")
    print(f"memory ratio       : {memory_ratio:.3f}x (target <= {MEMORY_TARGET}x)")

    ok = speedup >= SPEEDUP_TARGET and memory_ratio <= MEMORY_TARGET
    print("RESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
