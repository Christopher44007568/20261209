"""Tiny trainable embedding table + optimizer step for the contrastive system.

The merge produces a canonical feature table; this module wraps it as a
trainable ``nn.Parameter`` and drives the same two loss schedules used by the
benchmark. It is deliberately minimal (a "mini PyTorch contrastive system")
while exercising the full align -> merge -> loss -> backward -> update loop.
"""

from __future__ import annotations

import torch
from torch import nn

from .loss import chunked_train_step, serial_train_step
from .types import MergedBatch


class ContrastiveEmbedding(nn.Module):
    """One embedding vector per canonical sample ID."""

    def __init__(self, num_samples: int, dim: int, dtype: torch.dtype = torch.float32,
                 init_scale: float = 0.1) -> None:
        super().__init__()
        generator = torch.Generator().manual_seed(20261209)
        weight = torch.randn(num_samples, dim, generator=generator, dtype=dtype) * init_scale
        self.weight = nn.Parameter(weight)

    def embeddings(self) -> torch.Tensor:
        return self.weight


def contrastive_optimizer_step(
    model: ContrastiveEmbedding,
    batch: MergedBatch,
    optimizer: torch.optim.Optimizer,
    *,
    temperature: float = 0.07,
    chunk_size: int = 16,
    chunked: bool = True,
) -> float:
    """One optimizer step; returns the mean row loss value."""

    optimizer.zero_grad(set_to_none=True)
    if chunked:
        loss_value = chunked_train_step(
            batch, model.weight, temperature=temperature, chunk_size=chunk_size
        )
    else:
        loss_value = serial_train_step(batch, model.weight, temperature=temperature)
    optimizer.step()
    return loss_value
