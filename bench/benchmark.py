#!/usr/bin/env python3
"""Benchmark the stdlib sparse embedding-bag layer against a dense reference.

The benchmark builds one ragged workload with duplicate IDs, missing sentinels,
empty bags, and heavily unequal shard sizes.  The sparse run uses forked worker
processes and compact arrays; the baseline is the same scalar dense embedding
bag math followed by a full-vocabulary SGD update.

Example:
    python3 bench/benchmark.py --output artifacts/benchmark-result.json
"""

from __future__ import annotations

import argparse
import json
import os
import random
import resource
import sys
import time
from array import array
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sparse_embedding_bag import BagShard, DenseEmbeddingBagReference, SparseEmbeddingBagLayer, seed_layer_from_reference


def build_workload(args: argparse.Namespace):
    rng = random.Random(args.seed)
    shard_count = max(1, args.shards)

    # Log/skewed weights make a few logical shards much larger than others.
    raw_weights = [rng.choice([0.08, 0.25, 1.0, 1.0, 1.0, 2.0, 8.0, 24.0]) for _ in range(shard_count)]
    weight_sum = sum(raw_weights)
    bag_counts = [max(1, int(round(args.bags * weight / weight_sum))) for weight in raw_weights]
    while sum(bag_counts) > args.bags:
        index = max(range(shard_count), key=lambda i: bag_counts[i])
        if bag_counts[index] <= 1:
            break
        bag_counts[index] -= 1
    while sum(bag_counts) < args.bags:
        bag_counts[rng.randrange(shard_count)] += 1

    shards: list[BagShard] = []
    combined_ids: list[int] = []
    combined_offsets = [0]
    combined_grad = array("d")
    global_bag = 0

    for shard_index, bag_count in enumerate(bag_counts):
        ids: list[int] = []
        offsets = [0]
        grad_flat = array("d")
        bag_lengths: list[int] = []

        for _ in range(bag_count):
            roll = rng.random()
            if roll < args.empty_rate:
                length = 0
            elif roll < 0.22:
                length = rng.randint(1, 4)
            elif roll < 0.94:
                length = max(1, int(rng.gauss(args.avg_length, max(1.0, args.avg_length * 0.45))))
            else:
                length = rng.randint(max(8, args.avg_length * 3), args.avg_length * 9)
            bag_lengths.append(length)

            for _ in range(length):
                if rng.random() < args.missing_rate:
                    ids.append(-1)
                elif rng.random() < 0.28:
                    ids.append(rng.randrange(min(args.hot_ids, args.unique)))
                else:
                    ids.append(rng.randrange(args.unique))

            offsets.append(len(ids))
            for _dimension in range(args.dim):
                grad_flat.append(rng.uniform(-1.0, 1.0))
            global_bag += 1

        bag_indices = array("I", range(global_bag - bag_count, global_bag))
        shards.append(
            BagShard(
                ids,
                offsets,
                grad_flat,
                args.dim,
                bag_indices=bag_indices,
                mode="sum",
                name=f"skew-shard-{shard_index:02d}-bags-{bag_count}",
            )
        )

        id_offset = len(combined_ids)
        combined_ids.extend(ids)
        for local_offset in offsets[1:]:
            combined_offsets.append(id_offset + int(local_offset))
        combined_grad.extend(grad_flat)

    observed = sorted({feature_id for feature_id in combined_ids if feature_id != -1})
    total_positions = len(combined_ids)
    valid_positions = sum(1 for feature_id in combined_ids if feature_id != -1)
    return {
        "shards": shards,
        "combined_ids": combined_ids,
        "combined_offsets": combined_offsets,
        "combined_grad": combined_grad,
        "observed": observed,
        "bag_count": global_bag,
        "total_positions": total_positions,
        "valid_positions": valid_positions,
        "shard_bag_counts": bag_counts,
    }


def time_steps(function, iterations: int, warmup: int) -> float:
    for _ in range(warmup):
        function()
    start = time.perf_counter()
    for _ in range(iterations):
        function()
    return time.perf_counter() - start


def rss_bytes():
    parent_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    children_kb = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    return {
        "parent_max_rss_kib": int(parent_kb),
        "children_max_rss_kib": int(children_kb),
        "max_process_rss_bytes": max(int(parent_kb), int(children_kb)) * 1024,
    }


def run(args: argparse.Namespace) -> dict:
    workload = build_workload(args)
    dtype_bytes = array(args.dtype).itemsize

    reference = DenseEmbeddingBagReference(
        args.vocab, args.dim, dtype=args.dtype, seed=args.seed, initial_scale=0.05
    )
    layer = SparseEmbeddingBagLayer(
        args.dim,
        dtype=args.dtype,
        seed=args.seed,
        num_workers=args.workers,
        backend=args.backend,
    )
    seed_layer_from_reference(layer, reference, workload["observed"])

    sparse_step = lambda: layer.train_shards(
        workload["shards"], lr=args.lr, return_gradients=False
    )
    dense_step = lambda: reference.train_batch(
        workload["combined_ids"],
        workload["combined_offsets"],
        workload["combined_grad"],
        lr=args.lr,
        mode="sum",
    )

    sparse_elapsed = time_steps(sparse_step, args.iters, args.warmup)
    dense_elapsed = time_steps(dense_step, args.iters, args.warmup)

    sparse_per_step = sparse_elapsed / args.iters
    dense_per_step = dense_elapsed / args.iters
    speedup = dense_per_step / sparse_per_step
    bags_per_second_sparse = workload["bag_count"] / sparse_per_step
    bags_per_second_dense = workload["bag_count"] / dense_per_step

    memory_report = layer.memory_report()
    memory = rss_bytes()
    effective_nonzero_bytes = memory_report["embedding_bytes"]
    compact_ratio = memory_report["table_bytes"] / max(1, effective_nonzero_bytes)

    result = {
        "status": "pass" if speedup >= args.required_speedup and compact_ratio <= args.memory_ratio_limit else "fail",
        "arguments": vars(args),
        "workload": {
            key: value
            for key, value in workload.items()
            if key not in ("shards", "combined_ids", "combined_offsets", "combined_grad", "observed")
        },
        "observed_unique_ids": len(workload["observed"]),
        "timing": {
            "iterations": args.iters,
            "warmup": args.warmup,
            "dense_elapsed_seconds": dense_elapsed,
            "sparse_elapsed_seconds": sparse_elapsed,
            "dense_per_step_seconds": dense_per_step,
            "sparse_per_step_seconds": sparse_per_step,
            "dense_bags_per_second": bags_per_second_dense,
            "sparse_bags_per_second": bags_per_second_sparse,
            "speedup_dense_over_sparse": speedup,
            "required_speedup": args.required_speedup,
        },
        "memory": {
            "effective_nonzero_embedding_bytes": effective_nonzero_bytes,
            "compact_table_bytes": memory_report["table_bytes"],
            "compact_storage_ratio": compact_ratio,
            "required_compact_ratio": args.memory_ratio_limit,
            **memory,
            "layer_report": memory_report,
        },
        "environment": {
            "python": sys.version.split()[0],
            "cpu_count": os.cpu_count(),
            "platform": sys.platform,
        },
    }
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bags", type=int, default=8000)
    parser.add_argument("--avg-length", type=int, default=16)
    parser.add_argument("--empty-rate", type=float, default=0.025)
    parser.add_argument("--missing-rate", type=float, default=0.03)
    parser.add_argument("--unique", type=int, default=3000)
    parser.add_argument("--hot-ids", type=int, default=24)
    parser.add_argument("--vocab", type=int, default=100000)
    parser.add_argument("--dim", type=int, default=32)
    parser.add_argument("--shards", type=int, default=64)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--backend", choices=("process", "thread", "inline"), default="process")
    parser.add_argument("--dtype", choices=("f", "d"), default="f")
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--iters", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--seed", type=int, default=20261209)
    parser.add_argument("--required-speedup", type=float, default=2.0)
    parser.add_argument("--memory-ratio-limit", type=float, default=1.4)
    parser.add_argument("--output", default=str(ROOT / "artifacts" / "benchmark-result.json"))
    args = parser.parse_args()

    result = run(args)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    timing = result["timing"]
    memory = result["memory"]
    print(f"workload: {result['workload']['bag_count']} bags, "
          f"{result['workload']['valid_positions']} valid positions, "
          f"{result['observed_unique_ids']} unique IDs, {args.shards} shards")
    print(f"dense  : {timing['dense_per_step_seconds']:8.4f}s/step "
          f"({timing['dense_bags_per_second']:9.0f} bags/s)")
    print(f"sparse : {timing['sparse_per_step_seconds']:8.4f}s/step "
          f"({timing['sparse_bags_per_second']:9.0f} bags/s, {args.workers} workers)")
    print(f"speedup: {timing['speedup_dense_over_sparse']:.2f}x "
          f"(required >= {args.required_speedup:.2f}x)")
    print(f"memory : compact table/nonzero embeddings = {memory['compact_storage_ratio']:.3f} "
          f"(limit {args.memory_ratio_limit:.2f}); "
          f"max RSS={memory['max_process_rss_bytes'] / 1024 / 1024:.1f} MiB")
    print(f"wrote {output_path}")
    if result["status"] != "pass":
        print("FAIL: benchmark acceptance threshold not met")
        return 1
    print("PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
