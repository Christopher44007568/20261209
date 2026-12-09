"""Throughput benchmark: vocab-parallel CE vs single-device baseline.

Both configurations run the same global workload per step -- an LM-head
matmul followed by cross-entropy and backpropagation:

* baseline: one process (one "device") with ``--threads`` OMP threads,
  full ``[batch, vocab]`` logits, ``torch.nn.functional.cross_entropy``.
* parallel: ``--world-size`` processes ("devices"), each with ``--threads``
  OMP threads, holding a ``vocab / world_size`` shard of the LM head and
  using :class:`VocabParallelCrossEntropyLoss`.

The parallel run therefore has ``world_size`` times as many devices, exactly
like single-GPU vs multi-GPU training.  Samples-per-minute must improve by
at least 50% (factor 1.5) or the script exits non-zero.

Usage:  python benchmarks/throughput.py [--world-size 4] [--threads 2] ...
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from vocab_parallel_ce import VocabParallelCrossEntropyLoss, VocabPartition


def _make_data(args):
    gen = torch.Generator().manual_seed(2024)
    hidden_states = torch.randn(args.batch, args.hidden, generator=gen)
    weight = torch.randn(args.hidden, args.vocab, generator=gen) * 0.02
    targets = torch.randint(0, args.vocab, (args.batch,), generator=gen)
    return hidden_states, weight, targets


def run_baseline(args) -> float:
    """Single-device baseline; returns samples per minute."""
    torch.set_num_threads(args.threads)
    hidden_states, weight, targets = _make_data(args)
    weight.requires_grad_(True)

    def step():
        logits = hidden_states @ weight
        loss = F.cross_entropy(logits, targets)
        loss.backward()
        weight.grad = None

    for _ in range(args.warmup):
        step()
    start = time.perf_counter()
    for _ in range(args.iters):
        step()
    elapsed = time.perf_counter() - start
    return args.batch * args.iters / elapsed * 60.0


def _parallel_worker(rank, world_size, init_file, args, result_path):
    torch.set_num_threads(args.threads)
    dist.init_process_group(
        "gloo", init_method=f"file://{init_file}", rank=rank, world_size=world_size
    )
    partition = VocabPartition.balanced(args.vocab, world_size)
    module = VocabParallelCrossEntropyLoss(partition)
    start_col, end_col = partition.shard_range(rank)

    hidden_states, weight, targets = _make_data(args)
    shard_weight = weight[:, start_col:end_col].clone().requires_grad_(True)

    def step():
        logits = hidden_states @ shard_weight
        loss = module(logits, targets)
        loss.backward()
        shard_weight.grad = None

    for _ in range(args.warmup):
        step()
    dist.barrier()
    start = time.perf_counter()
    for _ in range(args.iters):
        step()
    dist.barrier()
    elapsed = time.perf_counter() - start

    if rank == 0:
        samples_per_min = args.batch * args.iters / elapsed * 60.0
        with open(result_path, "w") as handle:
            json.dump({"samples_per_min": samples_per_min}, handle)
    dist.destroy_process_group()


def run_parallel(args) -> float:
    """Multi-device vocab-parallel run; returns samples per minute."""
    with tempfile.TemporaryDirectory() as tmpdir:
        result_path = os.path.join(tmpdir, "result.json")
        init_file = os.path.join(tmpdir, "dist_init")
        mp.start_processes(
            _parallel_worker,
            args=(args.world_size, init_file, args, result_path),
            nprocs=args.world_size,
            join=True,
            start_method="fork",
        )
        with open(result_path) as handle:
            return json.load(handle)["samples_per_min"]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vocab", type=int, default=50257)
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--batch", type=int, default=2048)
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--threads", type=int, default=1,
                        help="OMP threads per device (same for baseline and parallel)")
    parser.add_argument("--world-size", type=int, default=8)
    parser.add_argument("--required-speedup", type=float, default=1.5)
    args = parser.parse_args()

    parallel_rate = run_parallel(args)
    baseline_rate = run_baseline(args)
    speedup = parallel_rate / baseline_rate

    print(f"single-device baseline : {baseline_rate:12.0f} samples/min")
    print(f"vocab-parallel x{args.world_size}    : {parallel_rate:12.0f} samples/min")
    print(f"speedup                : {speedup:12.2f}x "
          f"(required >= {args.required_speedup:.2f}x)")
    if speedup < args.required_speedup:
        print("FAIL: throughput target not met")
        return 1
    print("PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
