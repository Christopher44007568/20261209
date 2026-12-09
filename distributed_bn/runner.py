"""Process-group launcher shared by tests and benchmarks."""

from __future__ import annotations

import json
import os
import tempfile

import torch.multiprocessing as mp

from .worker import TrainConfig, find_free_port, worker_main


def run_distributed(
    world_size: int,
    cfg: TrainConfig,
    result_dir: str | None = None,
) -> tuple[list[dict], str]:
    """Spawn ``world_size`` workers, run the training loop, collect results."""
    own_dir = result_dir is None
    if own_dir:
        result_dir = tempfile.mkdtemp(prefix="distbn_")
    os.makedirs(result_dir, exist_ok=True)
    port = find_free_port()
    if world_size == 1:
        worker_main(0, 1, port, cfg, result_dir)
    else:
        mp.spawn(worker_main, args=(world_size, port, cfg, result_dir), nprocs=world_size, join=True)
    results = []
    for rank in range(world_size):
        with open(os.path.join(result_dir, f"rank{rank}.json")) as f:
            results.append(json.load(f))
    return results, result_dir
