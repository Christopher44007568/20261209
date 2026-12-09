"""Restore-time benchmark: ckptool sharded restore vs naive torch.save/load.

Baseline (naive multi-worker pattern): every worker keeps its own full
``torch.save`` checkpoint and restores it with ``torch.load``.
Ours: one shared sharded checkpoint; each worker reads only its 1/W
slice, in parallel, with full sha256 block verification.

Integrity gate: the restored state is gathered and compared bitwise
against the original. If anything is missing or corrupt, the run is
invalid and no time savings are counted (exit 1).
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import statistics
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ckptool import gather, load_sharded, save_sharded  # noqa: E402


def build_state(target_mb: float, seed: int = 0) -> dict[str, torch.Tensor]:
    """Synthetic but realistic model + Adam state (~target_mb total)."""
    rng = np.random.default_rng(seed)
    bytes_per_layer = 3 * 1024 * 1024 * 4  # weight + exp_avg + exp_avg_sq
    layers = max(1, int(target_mb * 1024 * 1024 / bytes_per_layer))
    state: dict[str, torch.Tensor] = {}
    for i in range(layers):
        w = torch.as_tensor(rng.standard_normal((1024, 1024)), dtype=torch.float32)
        state[f"model.layer{i}.weight"] = w
        state[f"model.layer{i}.bias"] = torch.as_tensor(
            rng.standard_normal(1024), dtype=torch.float32
        )
        state[f"optim.exp_avg.layer{i}"] = w * 0.1
        state[f"optim.exp_avg_sq.layer{i}"] = w * 0.01
    state["optim.step"] = torch.tensor(1000, dtype=torch.int64)
    return state


def dir_size(path: Path) -> int:
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())


def _baseline_worker(path: str, barrier, queue) -> None:
    barrier.wait()
    start = time.perf_counter()
    restored = torch.load(path, weights_only=False)
    checksum = sum(t.numpy().sum() for t in restored.values())
    elapsed = time.perf_counter() - start
    queue.put((elapsed, float(checksum)))


def _ckptool_worker(directory: str, workers: int, rank: int, threads: int,
                    barrier, queue) -> None:
    barrier.wait()
    start = time.perf_counter()
    part = load_sharded(
        directory, num_workers=workers, worker_rank=rank, thread_count=threads
    )
    checksum = sum(s.array.sum() for s in part.tensors.values())
    elapsed = time.perf_counter() - start
    queue.put((elapsed, float(checksum)))


def _run_workers(target, args_per_worker) -> list:
    """Fork one process per worker (like real distributed training),
    release them simultaneously, and collect per-worker timings."""
    ctx = mp.get_context("fork")
    barrier = ctx.Barrier(len(args_per_worker))
    queue = ctx.Queue()
    procs = [
        ctx.Process(target=target, args=(*a, barrier, queue))
        for a in args_per_worker
    ]
    for p in procs:
        p.start()
    for p in procs:
        p.join()
    results = [queue.get() for _ in procs]
    return results


def bench_restore(args) -> dict:
    state = build_state(args.mb)
    raw_bytes = sum(t.numel() * t.element_size() for t in state.values())
    report: dict = {"workers": args.workers, "state_mb": raw_bytes / 2**20}
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        # save: naive per-worker torch.save vs one ckptool sharded checkpoint
        baseline_files = []
        for w in range(args.workers):
            path = tmp / f"baseline-worker{w}.pt"
            torch.save(state, path)
            baseline_files.append(path)
        ckpt_dir = tmp / "ckptool"
        save_sharded(state, ckpt_dir, num_shards=args.shards, thread_count=args.threads)
        report["storage"] = {
            "naive_bytes": sum(f.stat().st_size for f in baseline_files),
            "ckptool_bytes": dir_size(ckpt_dir),
            "raw_bytes": raw_bytes,
        }

        def wall_time(results: list) -> float:
            return max(elapsed for elapsed, _ in results)

        base_times = []
        for _ in range(args.runs):
            results = _run_workers(
                _baseline_worker, [(str(f),) for f in baseline_files]
            )
            base_times.append(wall_time(results))

        our_times = []
        for _ in range(args.runs):
            results = _run_workers(
                _ckptool_worker,
                [(str(ckpt_dir), args.workers, r, args.threads)
                 for r in range(args.workers)],
            )
            our_times.append(wall_time(results))

        # integrity gate (untimed): full restore, gather, bitwise compare
        parts = [
            load_sharded(ckpt_dir, num_workers=args.workers, worker_rank=r,
                         thread_count=args.threads)
            for r in range(args.workers)
        ]
        gathered = gather(parts)
        for name, tensor in state.items():
            if not np.array_equal(gathered[name], tensor.numpy()):
                report["valid"] = False
                report["error"] = f"state mismatch on {name}; time gains void"
                return report
        report["valid"] = True
        report["baseline_s"] = statistics.median(base_times)
        report["ckptool_s"] = statistics.median(our_times)
        report["reduction_pct"] = (1 - report["ckptool_s"] / report["baseline_s"]) * 100
        report["all_baseline_s"] = base_times
        report["all_ckptool_s"] = our_times
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mb", type=float, default=256.0, help="approx state size")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--shards", type=int, default=8)
    parser.add_argument("--threads", type=int, default=4, help="per-worker IO threads")
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--json", type=Path, default=None, help="write report JSON")
    args = parser.parse_args()

    report = bench_restore(args)
    if args.json:
        args.json.write_text(json.dumps(report, indent=2))
    storage = report["storage"]
    bloat = (storage["ckptool_bytes"] - storage["raw_bytes"]) / storage["raw_bytes"]
    print(f"state size:        {report['state_mb']:.1f} MiB, workers: {report['workers']}")
    print(f"storage naive:     {storage['naive_bytes'] / 2**20:.1f} MiB")
    print(f"storage ckptool:   {storage['ckptool_bytes'] / 2**20:.1f} MiB "
          f"(bloat vs raw: {bloat * 100:.2f}%)")
    if not report.get("valid"):
        print(f"INVALID RUN: {report['error']}")
        return 1
    print(f"baseline restore:  {report['baseline_s']:.3f}s  {report['all_baseline_s']}")
    print(f"ckptool restore:   {report['ckptool_s']:.3f}s  {report['all_ckptool_s']}")
    print(f"restore time reduction: {report['reduction_pct']:.1f}% (target >= 40%)")
    ok = report["reduction_pct"] >= 40.0 and bloat <= 0.20
    print("RESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
