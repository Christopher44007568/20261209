"""Throughput benchmark: distributed SyncBatchNorm vs unsynced single process.

Headline metric: aggregate samples/sec of the synchronized multi-worker run
divided by the unsynchronized single-process run. Requirement: >= 1.25.
"""

import argparse
import json

from distributed_bn.runner import run_distributed
from distributed_bn.worker import TrainConfig


def bench(world_size, sync, cfg):
    cfg = TrainConfig(**{**cfg.__dict__, "sync": sync})
    results, _ = run_distributed(world_size, cfg)
    elapsed = max(r["elapsed"] for r in results)
    samples = sum(r["samples"] for r in results)
    return samples / elapsed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--steps", type=int, default=25)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--target", type=float, default=1.25)
    args = parser.parse_args()

    cfg = TrainConfig(
        features=args.width,
        hidden=args.width,
        steps=args.steps,
        warmup=args.warmup,
        batch_size=args.batch_size,
        threads=1,
        ref_batch_size=args.batch_size * args.workers,
    )

    base = bench(1, False, cfg)
    print(f"unsynced single process : {base:10.1f} samples/s")

    synced = bench(args.workers, True, cfg)
    print(f"synced x{args.workers} workers    : {synced:10.1f} samples/s")

    unsynced_dist = bench(args.workers, False, cfg)
    print(f"unsynced x{args.workers} workers  : {unsynced_dist:10.1f} samples/s")

    ratio = synced / base
    overhead = 1.0 - synced / unsynced_dist
    print(f"scaling vs unsynced     : {ratio:.2f}x (target >= {args.target}x)")
    print(f"sync overhead           : {overhead * 100:.1f}%")
    print(json.dumps({"ratio": ratio, "ok": ratio >= args.target}))
    if ratio < args.target:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
