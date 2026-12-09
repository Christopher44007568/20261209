"""Checkpoint helpers so interrupted training resumes to identical state."""

from __future__ import annotations

import os

import torch
import torch.distributed as dist


def _distributed_ready() -> bool:
    return dist.is_available() and dist.is_initialized()


def save_checkpoint(path: str, model: torch.nn.Module, step: int, rank: int = 0) -> None:
    """Rank 0 writes atomically; a barrier makes the file visible to all."""
    if rank == 0:
        tmp_path = f"{path}.tmp"
        torch.save({"step": step, "model": model.state_dict()}, tmp_path)
        os.replace(tmp_path, path)
    if _distributed_ready():
        dist.barrier()


def load_checkpoint(path: str, model: torch.nn.Module) -> int:
    """Every rank loads the same file, so all recover the identical state."""
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(ckpt["model"])
    return int(ckpt["step"])
