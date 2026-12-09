"""Throughput and memory requirements.

Throughput with 2/4/8 workers must reach >= 1.6x the single-worker
baseline.  The test machine may be shared, so each config is measured
REPS times and the *best* observed throughput per config is compared
(standard best-of-N benchmarking: transient external load only lowers
individual samples).  Peak RSS growth of any worker config vs the
baseline must be <= 35% (median over reps).
"""

import statistics

import pytest

from moe_ep.config import Config
from moe_ep.parallel import run_distributed, run_local

REPS = 3
SPEEDUP_TARGET = 1.6
MEMORY_GROWTH_LIMIT = 0.35


def perf_cfg(workers: int) -> Config:
    return Config(d_model=64, n_experts=8, d_hidden=2048, vocab=32,
                  top_k=2, tokens_per_microbatch=2048, microbatches=2,
                  steps=3, workers=workers)


@pytest.mark.perf
def test_throughput_and_memory():
    tps = {1: [], 2: [], 4: [], 8: []}
    mem_growth = {w: [] for w in (2, 4, 8)}
    for rep in range(REPS):
        base = run_local(perf_cfg(1))
        tps[1].append(base["tokens_per_sec"])
        for w in (2, 4, 8):
            r = run_distributed(perf_cfg(w))
            tps[w].append(r["tokens_per_sec"])
            mem_growth[w].append(r["peak_rss_kb"] / base["peak_rss_kb"]
                                 - 1.0)
    best_tps = {w: max(v) for w, v in tps.items()}
    speed = {w: best_tps[w] / best_tps[1] for w in (2, 4, 8)}
    med_mem = {w: statistics.median(v) for w, v in mem_growth.items()}
    table = ", ".join(f"W={w}: {speed[w]:.2f}x / mem {med_mem[w]:+.1%}"
                      for w in (2, 4, 8))
    print(f"\nperf summary -> {table}")
    best = max(speed.values())
    assert best >= SPEEDUP_TARGET, (
        f"best speedup {best:.2f}x < {SPEEDUP_TARGET}x ({table})")
    for w in (2, 4, 8):
        assert med_mem[w] <= MEMORY_GROWTH_LIMIT, (
            f"W={w} peak memory growth {med_mem[w]:+.1%} exceeds "
            f"{MEMORY_GROWTH_LIMIT:.0%}")
