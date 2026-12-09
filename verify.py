"""End-to-end acceptance check for the expert-parallel pipeline.

Runs the single-machine reference plus 2/4/8-worker distributed runs
and verifies every requirement from the task statement:

1. kept-token logits / loss / parameter gradients: max relative error
   vs the reference <= 1e-6 (this pipeline achieves exact 0.0)
2. dropped token ids, counts and load statistics: exactly identical
3. reproducibility across worker counts and shard orders
4. throughput >= 1.6x the single-worker baseline (best of 2/4/8)
5. peak memory growth <= 35%

Writes a JSON report to artifacts/acceptance.json.
"""

from __future__ import annotations

import json
import os

from moe_ep.compare import compare_runs
from moe_ep.config import Config
from moe_ep.parallel import run_distributed, run_local


def correctness_cfg(workers: int, shard_order: str = "contiguous") -> Config:
    return Config(d_model=16, n_experts=8, d_hidden=24, vocab=8, top_k=2,
                  capacity_factor=0.75, tokens_per_microbatch=64,
                  microbatches=2, steps=2, lr=0.05, seed=2024,
                  workers=workers, shard_order=shard_order)


def perf_cfg(workers: int) -> Config:
    return Config(d_model=64, n_experts=8, d_hidden=2048, vocab=32,
                  top_k=2, tokens_per_microbatch=2048, microbatches=2,
                  steps=3, workers=workers)


def main() -> None:
    report: dict = {"correctness": {}, "reproducibility": {}, "perf": {}}

    print("== reference (1 worker) ==", flush=True)
    ref = run_local(correctness_cfg(1), collect_logits=True)

    for w in (2, 4, 8):
        print(f"== parity: {w} workers ==", flush=True)
        res = run_distributed(correctness_cfg(w), collect_logits=True)
        rep = compare_runs(ref, res, tol=1e-6)
        report["correctness"][f"workers_{w}"] = rep
        if not rep["ok"]:
            raise SystemExit(f"parity failed for {w} workers: "
                             + "; ".join(rep["errors"][:5]))

    for order in ("strided", "reversed"):
        print(f"== shard order: {order} ==", flush=True)
        res = run_distributed(correctness_cfg(4, order), collect_logits=True)
        rep = compare_runs(ref, res, tol=0.0)  # must be bit-exact
        report["reproducibility"][order] = rep
        if not rep["ok"]:
            raise SystemExit(f"shard order {order} not reproducible: "
                             + "; ".join(rep["errors"][:5]))

    print("== perf ==", flush=True)
    base = run_local(perf_cfg(1))
    report["perf"]["baseline_tokens_per_sec"] = base["tokens_per_sec"]
    report["perf"]["baseline_peak_rss_kb"] = base["peak_rss_kb"]
    best_speedup = 0.0
    for w in (2, 4, 8):
        r = run_distributed(perf_cfg(w))
        speedup = r["tokens_per_sec"] / base["tokens_per_sec"]
        growth = r["peak_rss_kb"] / base["peak_rss_kb"] - 1.0
        best_speedup = max(best_speedup, speedup)
        report["perf"][f"workers_{w}"] = {
            "tokens_per_sec": r["tokens_per_sec"],
            "speedup": speedup,
            "peak_rss_kb": r["peak_rss_kb"],
            "memory_growth": growth,
        }
        print(f"W={w}: {speedup:.2f}x, mem {growth:+.1%}", flush=True)
        assert growth <= 0.35, f"W={w} memory growth {growth:+.1%} > 35%"
    assert best_speedup >= 1.6, f"best speedup {best_speedup:.2f}x < 1.6x"
    report["perf"]["best_speedup"] = best_speedup
    report["ok"] = True

    os.makedirs("artifacts", exist_ok=True)
    with open("artifacts/acceptance.json", "w") as fh:
        json.dump(report, fh, indent=2)
    print("acceptance: OK -> artifacts/acceptance.json")


if __name__ == "__main__":
    main()
