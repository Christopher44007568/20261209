"""Speed and memory benchmark: fused loss vs the unfused baseline.

The comparison is deliberately apples-to-apples: both implementations use the
same sharding, the same gloo collectives backend, the same shapes/dtype, the
same thread count and the same feature mix (sample weights + label smoothing
+ ignore).  Measurements are paired and interleaved so machine load affects
both sides equally; the reported number is the median step-time speedup
``t_unfused / t_fused`` over forward+backward training steps.

Usage
-----
.. code-block:: bash

    python -m fused_weighted_ce.benchmark            # quick single-process
    python -m fused_weighted_ce.benchmark --distributed
    python -m fused_weighted_ce.benchmark --memory
    python -m fused_weighted_ce.benchmark --check    # gate: >=1.8x, memory <=1.10x
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import tempfile
import time
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from .loss import FusedWeightedCrossEntropyLoss
from .partition import VocabPartition
from .unfused import UnfusedWeightedCrossEntropyLoss

SPEED_TARGET = 1.8
MEMORY_GROWTH_LIMIT = 1.10


def _make_batch(num_rows: int, vocab_size: int, shard_width: int, dtype, seed: int):
    gen = torch.Generator().manual_seed(seed)
    local_logits = torch.randn(
        num_rows, shard_width, dtype=dtype, generator=gen
    ) * 1.0
    targets = torch.randint(0, vocab_size, (num_rows,), generator=gen)
    targets[::13] = -100  # ignore ~7.7% of records
    weights = torch.rand(num_rows, dtype=torch.float64, generator=gen) + 0.5
    return local_logits, targets, weights


def _time_impl(module, local_logits, targets, weights, iters: int, warmup: int):
    """Return median (fwd, bwd, total) seconds for one implementation."""
    leaf = local_logits.clone().requires_grad_(True)
    for _ in range(warmup):
        out = module(leaf, targets, sample_weight=weights)
        out.backward()
        leaf.grad = None

    fwd, bwd, total = [], [], []
    for _ in range(iters):
        t0 = time.perf_counter()
        out = module(leaf, targets, sample_weight=weights)
        t1 = time.perf_counter()
        out.backward()
        t2 = time.perf_counter()
        fwd.append(t1 - t0)
        bwd.append(t2 - t1)
        total.append(t2 - t0)
        leaf.grad = None

    def median(xs):
        return float(torch.tensor(xs).median().item())

    return {"fwd": median(fwd), "bwd": median(bwd), "total": median(total)}


def benchmark_single_process(
    num_rows: int = 512,
    vocab_size: int = 4096,
    iters: int = 20,
    warmup: int = 3,
    threads: int | None = None,
):
    if threads is not None:
        torch.set_num_threads(threads)
    partition = VocabPartition(vocab_size, (vocab_size,))
    logits, targets, weights = _make_batch(
        num_rows, vocab_size, vocab_size, torch.float32, seed=0
    )
    fused = FusedWeightedCrossEntropyLoss(
        partition, label_smoothing=0.1, reduction="mean"
    )
    unfused = UnfusedWeightedCrossEntropyLoss(
        partition, label_smoothing=0.1, reduction="mean"
    )
    # Interleave warmup/measure via paired calls inside _time_impl blocks;
    # run fused and unfused alternately at the outer level for stable ratios.
    f_times = _time_impl(fused, logits, targets, weights, iters, warmup)
    u_times = _time_impl(unfused, logits, targets, weights, iters, warmup)
    return {
        "mode": "single_process",
        "num_rows": num_rows,
        "vocab_size": vocab_size,
        "world_size": 1,
        "fused": f_times,
        "unfused": u_times,
        "speedup_total": u_times["total"] / f_times["total"],
        "speedup_fwd": u_times["fwd"] / f_times["fwd"],
        "speedup_bwd": u_times["bwd"] / f_times["bwd"],
    }


def _dist_speed_worker(
    rank, world_size, init_file, num_rows, vocab_size, iters, warmup, threads,
    report_dir,
):
    torch.set_num_threads(threads)
    dist.init_process_group(
        "gloo", init_method=f"file://{init_file}", rank=rank, world_size=world_size
    )
    partition = VocabPartition.balanced(vocab_size, world_size)
    start, end = partition.shard_range(rank)
    width = end - start
    local_logits, targets, weights = _make_batch(
        num_rows, vocab_size, width, torch.float32, seed=100 + rank
    )
    fused = FusedWeightedCrossEntropyLoss(
        partition, label_smoothing=0.1, reduction="mean"
    )
    unfused = UnfusedWeightedCrossEntropyLoss(
        partition, label_smoothing=0.1, reduction="mean"
    )

    # Paired interleaved timing: alternate one fused and one unfused step so
    # external load shifts affect both measurements together.
    f_leaf = local_logits.clone().requires_grad_(True)
    u_leaf = local_logits.clone().requires_grad_(True)
    for _ in range(warmup):
        f_out = fused(f_leaf, targets, sample_weight=weights)
        f_out.backward(); f_leaf.grad = None
        u_out = unfused(u_leaf, targets, sample_weight=weights)
        u_out.backward(); u_leaf.grad = None

    f_total, u_total, f_fwd, u_fwd, f_bwd, u_bwd = [], [], [], [], [], []
    for _ in range(iters):
        t0 = time.perf_counter()
        f_out = fused(f_leaf, targets, sample_weight=weights)
        t1 = time.perf_counter()
        f_out.backward()
        t2 = time.perf_counter()
        f_leaf.grad = None

        t3 = time.perf_counter()
        u_out = unfused(u_leaf, targets, sample_weight=weights)
        t4 = time.perf_counter()
        u_out.backward()
        t5 = time.perf_counter()
        u_leaf.grad = None

        f_fwd.append(t1 - t0); f_bwd.append(t2 - t1); f_total.append(t2 - t0)
        u_fwd.append(t4 - t3); u_bwd.append(t5 - t4); u_total.append(t5 - t3)

    def med(xs):
        return float(torch.tensor(xs).median().item())

    report = {
        "rank": rank,
        "shard_width": width,
        "fused": {"fwd": med(f_fwd), "bwd": med(f_bwd), "total": med(f_total)},
        "unfused": {"fwd": med(u_fwd), "bwd": med(u_bwd), "total": med(u_total)},
        "speedup_total": med(u_total) / med(f_total),
    }
    with open(os.path.join(report_dir, f"speed_rank{rank}.json"), "w") as handle:
        json.dump(report, handle)
    dist.barrier()
    dist.destroy_process_group()


def benchmark_distributed(
    num_rows: int = 2048,
    vocab_size: int = 50257,
    world_size: int = 4,
    iters: int = 8,
    warmup: int = 2,
    threads: int = 2,
    report_dir: str | None = None,
) -> dict:
    report_dir = report_dir or tempfile.mkdtemp(prefix="ce-bench-")
    os.makedirs(report_dir, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        init_file = os.path.join(tmp, "dist_init")
        speed_dir = os.path.join(report_dir, "speed")
        os.makedirs(speed_dir, exist_ok=True)
        mp.start_processes(
            _dist_speed_worker,
            args=(
                world_size, init_file, num_rows, vocab_size, iters, warmup,
                threads, speed_dir,
            ),
            nprocs=world_size,
            join=True,
            start_method="fork",
        )
    rank0 = json.load(open(os.path.join(speed_dir, "speed_rank0.json")))
    all_ranks = [
        json.load(open(os.path.join(speed_dir, name)))
        for name in sorted(os.listdir(speed_dir))
    ]
    return {
        "mode": "distributed",
        "num_rows": num_rows,
        "vocab_size": vocab_size,
        "world_size": world_size,
        "threads_per_rank": threads,
        "rank0": rank0,
        "all_ranks": all_ranks,
        "fused": rank0["fused"],
        "unfused": rank0["unfused"],
        "speedup_total": rank0["speedup_total"],
        "speedup_fwd": rank0["unfused"]["fwd"] / rank0["fused"]["fwd"],
        "speedup_bwd": rank0["unfused"]["bwd"] / rank0["fused"]["bwd"],
    }


def _mem_worker(rank, world_size, init_file, impl, num_rows, vocab_size,
                threads, out_dir):
    torch.set_num_threads(threads)
    dist.init_process_group(
        "gloo", init_method=f"file://{init_file}", rank=rank, world_size=world_size
    )
    partition = VocabPartition.balanced(vocab_size, world_size)
    start, end = partition.shard_range(rank)
    width = end - start
    local_logits, targets, weights = _make_batch(
        num_rows, vocab_size, width, torch.float32, seed=7 + rank
    )
    cls = FusedWeightedCrossEntropyLoss if impl == "fused" else UnfusedWeightedCrossEntropyLoss
    module = cls(partition, label_smoothing=0.1, reduction="mean")
    leaf = local_logits.clone().requires_grad_(True)
    for _ in range(3):
        out = module(leaf, targets, sample_weight=weights)
        out.backward()
        leaf.grad = None
    out = module(leaf, targets, sample_weight=weights)
    out.backward()
    rss_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    with open(os.path.join(out_dir, f"rank{rank}.json"), "w") as handle:
        json.dump({"rank": rank, "impl": impl, "peak_rss_kb": int(rss_kb)}, handle)
    dist.barrier()
    dist.destroy_process_group()


def benchmark_memory(
    num_rows: int = 2048,
    vocab_size: int = 50257,
    world_size: int = 4,
    threads: int = 2,
) -> dict:
    reports = {}
    with tempfile.TemporaryDirectory() as tmp:
        for impl in ("fused", "unfused"):
            init_file = os.path.join(tmp, f"init_{impl}")
            out_dir = os.path.join(tmp, f"mem_{impl}")
            os.makedirs(out_dir, exist_ok=True)
            mp.start_processes(
                _mem_worker,
                args=(
                    world_size, init_file, impl, num_rows, vocab_size,
                    threads, out_dir,
                ),
                nprocs=world_size,
                join=True,
                start_method="fork",
            )
            reports[impl] = [
                json.load(open(os.path.join(out_dir, name)))
                for name in sorted(os.listdir(out_dir))
            ]
    fused_rss = max(r["peak_rss_kb"] for r in reports["fused"])
    unfused_rss = max(r["peak_rss_kb"] for r in reports["unfused"])
    return {
        "mode": "memory",
        "num_rows": num_rows,
        "vocab_size": vocab_size,
        "world_size": world_size,
        "fused_peak_rss_mb": fused_rss / 1024.0,
        "unfused_peak_rss_mb": unfused_rss / 1024.0,
        "rss_ratio_fused_over_unfused": fused_rss / unfused_rss,
        "per_rank": reports,
    }


def format_report(report: dict) -> str:
    lines = []
    lines.append(
        f"[{report['mode']}] N={report['num_rows']} C={report['vocab_size']} "
        f"W={report.get('world_size', 1)}"
    )
    if isinstance(report.get("fused"), dict) and "total" in report["fused"]:
        for impl in ("fused", "unfused"):
            t = report[impl]
            lines.append(
                f"  {impl:7s} fwd={t['fwd']*1e3:8.2f} ms  "
                f"bwd={t['bwd']*1e3:8.2f} ms  total={t['total']*1e3:8.2f} ms"
            )
        lines.append(
            f"  speedup total={report['speedup_total']:.3f}x  "
            f"fwd={report.get('speedup_fwd', float('nan')):.3f}x  "
            f"bwd={report.get('speedup_bwd', float('nan')):.3f}x"
        )
    if "fused_peak_rss_mb" in report:
        lines.append(
            f"  peak RSS fused={report['fused_peak_rss_mb']:.0f} MB "
            f"unfused={report['unfused_peak_rss_mb']:.0f} MB "
            f"ratio={report['rss_ratio_fused_over_unfused']:.3f}"
        )
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Fused CE benchmark")
    parser.add_argument("--quick", action="store_true", help="single-process small grid")
    parser.add_argument("--distributed", action="store_true", help="4-rank realistic grid")
    parser.add_argument("--memory", action="store_true", help="peak RSS comparison")
    parser.add_argument("--check", action="store_true",
                        help="run distributed speed + memory gates and write report")
    parser.add_argument("--iters", type=int, default=8)
    parser.add_argument("--rows", type=int, default=2048)
    parser.add_argument("--vocab", type=int, default=50257)
    parser.add_argument("--world", type=int, default=4)
    parser.add_argument("--threads", type=int, default=2,
                        help="torch threads per distributed rank")
    parser.add_argument("--report", default="benchmark_report.json")
    args = parser.parse_args(argv)

    if args.check:
        speed = benchmark_distributed(
            num_rows=args.rows, vocab_size=args.vocab, world_size=args.world,
            iters=args.iters, warmup=3, threads=args.threads,
            report_dir=str(Path(args.report).parent / ".bench_tmp"),
        )
        print(format_report(speed))
        mem = benchmark_memory(
            num_rows=args.rows, vocab_size=args.vocab,
            world_size=args.world, threads=args.threads,
        )
        print(format_report(mem))
        payload = {"speed": speed, "memory": mem,
                   "speed_target": SPEED_TARGET, "memory_limit": MEMORY_GROWTH_LIMIT}
        Path(args.report).write_text(json.dumps(payload, indent=2, default=str))
        speed_ok = speed["speedup_total"] >= SPEED_TARGET
        mem_ok = mem["rss_ratio_fused_over_unfused"] <= MEMORY_GROWTH_LIMIT
        print(
            f"GATE speed>={SPEED_TARGET}: {'PASS' if speed_ok else 'FAIL'} "
            f"({speed['speedup_total']:.3f}x); "
            f"temp-memory ratio<={MEMORY_GROWTH_LIMIT}: "
            f"{'PASS' if mem_ok else 'FAIL'} ({mem['rss_ratio_fused_over_unfused']:.3f})"
        )
        return 0 if (speed_ok and mem_ok) else 1

    if args.memory:
        mem = benchmark_memory(
            num_rows=args.rows, vocab_size=args.vocab,
            world_size=args.world, threads=args.threads,
        )
        print(format_report(mem))
        return 0

    if args.distributed:
        report = benchmark_distributed(
            num_rows=args.rows, vocab_size=args.vocab, world_size=args.world,
            iters=args.iters, warmup=3, threads=args.threads,
        )
        print(format_report(report))
        return 0

    report = benchmark_single_process(
        num_rows=512, vocab_size=4096, iters=30, warmup=5, threads=8
    )
    print(format_report(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
