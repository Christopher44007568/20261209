"""Shared training-loop runtime used by the tests and the benchmark.

Data is generated deterministically from (seed, step, rank), so a run that
is interrupted and resumed observes exactly the same batches, and a
single-process baseline can regenerate the identical global batches.
"""

from __future__ import annotations

import json
import os
import socket
import time
from dataclasses import dataclass, field

import torch
import torch.distributed as dist
from torch import nn

from .checkpoint import load_checkpoint, save_checkpoint
from .sync_bn import SyncBatchNorm


@dataclass
class TrainConfig:
    features: int = 64
    hidden: int = 64
    steps: int = 10
    batch_size: int = 32
    seed: int = 1234
    sync: bool = True
    momentum: float | None = 0.1
    ref_batch_size: float | None = None
    threads: int = 1
    lr: float = 0.0
    dtype: str = "float32"
    warmup: int = 0
    batch_schedule: dict = field(default_factory=dict)
    ckpt_path: str | None = None
    ckpt_every: int = 0

    def batch_size_at(self, step: int, rank: int) -> int:
        return int(self.batch_schedule.get((step, rank), self.batch_size))


def find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def collect_bn_states(model: nn.Module) -> dict:
    states = {}
    for m in model.modules():
        if isinstance(m, SyncBatchNorm):
            states[f"bn{len(states)}"] = {
                "running_mean": m.running_mean.clone(),
                "running_var": m.running_var.clone(),
                "num_samples_tracked": m.num_samples_tracked.item(),
            }
    return states


def build_model(cfg: TrainConfig) -> nn.Sequential:
    torch.manual_seed(cfg.seed)
    bn_kwargs = dict(momentum=cfg.momentum, ref_batch_size=cfg.ref_batch_size, sync=cfg.sync)
    model = nn.Sequential(
        nn.Linear(cfg.features, cfg.hidden),
        SyncBatchNorm(cfg.hidden, **bn_kwargs),
        nn.GELU(),
        nn.Linear(cfg.hidden, cfg.hidden),
        SyncBatchNorm(cfg.hidden, **bn_kwargs),
    )
    if cfg.dtype == "float64":
        for p in model.modules():
            if isinstance(p, nn.Linear):
                p.to(torch.float64)
    return model


def generate_batch(cfg: TrainConfig, step: int, rank: int, n: int) -> torch.Tensor:
    g = torch.Generator().manual_seed((cfg.seed * 1_000_003) + step * 9973 + rank * 131)
    x = torch.randn(n, cfg.features, generator=g, dtype=torch.float64)
    scale = torch.linspace(0.5, 2.0, cfg.features, dtype=torch.float64)
    shift = torch.linspace(-1.0, 1.0, cfg.features, dtype=torch.float64)
    x = x * scale + shift + 0.01 * step
    return x.to(getattr(torch, cfg.dtype))


def train_steps(
    model: nn.Sequential,
    cfg: TrainConfig,
    rank: int,
    start_step: int,
    opt: torch.optim.Optimizer | None = None,
) -> float:
    model.train()
    if opt is None:
        opt = torch.optim.SGD(model.parameters(), lr=cfg.lr)
    t0 = None
    for step in range(start_step, cfg.steps):
        if step == start_step + cfg.warmup:
            t0 = time.perf_counter()
        n = cfg.batch_size_at(step, rank)
        x = generate_batch(cfg, step, rank, n)
        y = model(x)
        loss = y.square().mean() if y.numel() else y.sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if cfg.ckpt_path and cfg.ckpt_every and (step + 1) % cfg.ckpt_every == 0:
            save_checkpoint(cfg.ckpt_path, model, step + 1, rank=rank)
    if t0 is None:
        t0 = time.perf_counter()
    return time.perf_counter() - t0


def worker_main(rank: int, world_size: int, port: int, cfg: TrainConfig, result_dir: str) -> None:
    torch.set_num_threads(cfg.threads)
    if world_size > 1:
        dist.init_process_group(
            "gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=world_size
        )
    try:
        model = build_model(cfg)
        start_step = 0
        if cfg.ckpt_path and os.path.exists(cfg.ckpt_path):
            start_step = load_checkpoint(cfg.ckpt_path, model)
        elapsed = train_steps(model, cfg, rank, start_step)
        bn_states = {
            k: {
                "running_mean": v["running_mean"].tolist(),
                "running_var": v["running_var"].tolist(),
                "num_samples_tracked": v["num_samples_tracked"],
            }
            for k, v in collect_bn_states(model).items()
        }
        payload = {
            "rank": rank,
            "elapsed": elapsed,
            "samples": sum(
                cfg.batch_size_at(s, rank)
                for s in range(start_step + cfg.warmup, cfg.steps)
            ),
            "bn": bn_states,
            "buffer_bytes": sum(
                m.stats_buffer_bytes() for m in model.modules() if isinstance(m, SyncBatchNorm)
            ),
        }
        with open(os.path.join(result_dir, f"rank{rank}.json"), "w") as f:
            json.dump(payload, f)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def run_single_machine_baseline(cfg: TrainConfig, world_size: int) -> dict:
    """Unsynchronized single-process reference over the same global batches.

    Each step consumes the concatenation of what every worker would see,
    so its running statistics are the ground truth for the distributed run.
    """
    torch.set_num_threads(cfg.threads)
    base_cfg = TrainConfig(**{**cfg.__dict__, "sync": False})
    model = build_model(base_cfg)
    model.train()
    opt = torch.optim.SGD(model.parameters(), lr=cfg.lr)
    for step in range(cfg.steps):
        parts = [
            generate_batch(cfg, step, r, cfg.batch_size_at(step, r)) for r in range(world_size)
        ]
        x = torch.cat(parts, dim=0)
        y = model(x)
        loss = y.square().mean() if y.numel() else y.sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return collect_bn_states(model)
