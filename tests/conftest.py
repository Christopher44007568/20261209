"""Shared helpers for the distributed test-suite."""

from __future__ import annotations

import os
import sys
import tempfile

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def run_distributed(world_size: int, worker, *args, threads: int = 1) -> None:
    """Run ``worker(rank, world_size, init_file, *args)`` on ``world_size`` processes."""
    with tempfile.TemporaryDirectory() as tmpdir:
        init_file = os.path.join(tmpdir, "dist_init")
        mp.start_processes(
            worker,
            args=(world_size, init_file, threads, *args),
            nprocs=world_size,
            join=True,
            start_method="fork",
        )


def init_process(rank: int, world_size: int, init_file: str, threads: int = 1) -> None:
    torch.set_num_threads(threads)
    dist.init_process_group(
        "gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=world_size,
    )


def destroy_process() -> None:
    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()
