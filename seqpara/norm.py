"""Normalization and residual add operating on sequence shards.

Both LayerNorm and RMSNorm reduce exclusively over the hidden dimension, so the
statistics for a token never mix in tokens owned by another rank.  Running the
norm on a local shard is therefore bit-for-bit identical to running it on the
full sequence and slicing -- the layer-statistics definition is unchanged by the
sequence partition.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn


class LayerNorm(nn.Module):
    def __init__(self, hidden: int, eps: float = 1e-6):
        super().__init__()
        self.hidden = hidden
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(hidden))
        self.bias = nn.Parameter(torch.zeros(hidden))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.layer_norm(
            x, (self.hidden,), self.weight, self.bias, self.eps
        )


class RMSNorm(nn.Module):
    def __init__(self, hidden: int, eps: float = 1e-6):
        super().__init__()
        self.hidden = hidden
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(hidden))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        x64 = x.to(torch.float64)
        mean_square = x64.pow(2).mean(dim=-1, keepdim=True)
        normed = x64 * torch.rsqrt(mean_square + self.eps)
        return (normed.to(dtype)) * self.weight


def residual_add(shard: torch.Tensor, residual_shard: torch.Tensor) -> torch.Tensor:
    """Elementwise residual; trivially shard-local and exact when sliced."""
    return shard + residual_shard


def split_sequence(
    x: torch.Tensor, world_size: int
) -> tuple[list[torch.Tensor], list[int]]:
    """Partition the token dimension into ``world_size`` contiguous shards.

    Returns the shards and each shard's global token offset.  The last shard is
    allowed to be shorter (ragged tail) or even empty when there are fewer tokens
    than ranks.
    """
    total_tokens = x.shape[0]
    base = total_tokens // world_size
    remainder = total_tokens % world_size
    shards: list[torch.Tensor] = []
    offsets: list[int] = []
    start = 0
    for rank in range(world_size):
        length = base + (1 if rank < remainder else 0)
        end = start + length
        shards.append(x[start:end])
        offsets.append(start)
        start = end
    return shards, offsets


def shard_bounds(total_tokens: int, world_size: int, rank: int) -> tuple[int, int]:
    """Global [start, end) token bounds for a rank, supporting empty tails."""
    base = total_tokens // world_size
    remainder = total_tokens % world_size
    start = rank * base + min(rank, remainder)
    length = base + (1 if rank < remainder else 0)
    return start, start + length


def gather_shards(shards: list[torch.Tensor]) -> Optional[torch.Tensor]:
    """Inverse of :func:`split_sequence`, dropping empty tail shards."""
    non_empty = [s for s in shards if s.numel() > 0]
    if not non_empty:
        return None
    return torch.cat(non_empty, dim=0)
