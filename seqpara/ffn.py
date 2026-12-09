"""Feed-forward block: single-machine reference and sequence-parallel version.

Block (pre-norm transformer FFN), operating on token-major activations
``x`` of shape ``(num_tokens, hidden)``::

    h = x + drop2( W2( gelu( W1( norm(x) ) ) ) )

Two mathematically identical implementations are provided:

* :class:`ReferenceFFNBlock` runs the whole sequence on one device.
* :class:`SequenceParallelFFNBlock` runs one length shard per rank.  Linear
  layers are weight-replicated / activation-sharded, so the per-token GEMMs need
  no communication; only the parameter gradients are all-reduced (the accepted
  "temporary aggregation" cost).  Dropout masks are aligned by global token id.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from .dropout import AlignedDropout
from .norm import LayerNorm, RMSNorm


def make_norm(kind: str, hidden: int, eps: float) -> nn.Module:
    if kind == "layernorm":
        return LayerNorm(hidden, eps)
    if kind == "rmsnorm":
        return RMSNorm(hidden, eps)
    raise ValueError(f"unknown norm kind: {kind}")


@dataclass
class FFNConfig:
    hidden: int
    intermediate: int
    dropout_p: float = 0.1
    norm_kind: str = "layernorm"
    eps: float = 1e-6
    seed1: int = 1234567
    seed2: int = 7654321


class ReferenceFFNBlock(nn.Module):
    """Whole-sequence reference used as the correctness oracle."""

    def __init__(self, cfg: FFNConfig):
        super().__init__()
        self.cfg = cfg
        self.norm = make_norm(cfg.norm_kind, cfg.hidden, cfg.eps)
        self.w1 = nn.Linear(cfg.hidden, cfg.intermediate, bias=True)
        self.w2 = nn.Linear(cfg.intermediate, cfg.hidden, bias=True)
        self.drop1 = AlignedDropout(cfg.dropout_p, cfg.seed1)
        self.drop2 = AlignedDropout(cfg.dropout_p, cfg.seed2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        token_offset = 0
        batch = 1
        n = self.norm(x)
        a = F.gelu(self.w1(n), approximate="tanh")
        a = self.drop1(a, token_offset, batch)
        b = self.w2(a)
        b = self.drop2(b, token_offset, batch)
        return x + b


class SequenceParallelFFNBlock(nn.Module):
    """Sequence-parallel twin; call :meth:`forward_shard` once per rank shard."""

    def __init__(self, cfg: FFNConfig):
        super().__init__()
        self.cfg = cfg
        self.norm = make_norm(cfg.norm_kind, cfg.hidden, cfg.eps)
        self.w1 = nn.Linear(cfg.hidden, cfg.intermediate, bias=True)
        self.w2 = nn.Linear(cfg.intermediate, cfg.hidden, bias=True)
        self.drop1 = AlignedDropout(cfg.dropout_p, cfg.seed1)
        self.drop2 = AlignedDropout(cfg.dropout_p, cfg.seed2)

    def forward_shard(
        self, x_shard: torch.Tensor, token_offset: int, batch: int = 1
    ) -> torch.Tensor:
        if x_shard.numel() == 0:
            # Empty tail shard (fewer tokens than ranks): no statistics are
            # defined and nothing must be produced or communicated.
            return x_shard
        n = self.norm(x_shard)
        a = F.gelu(self.w1(n), approximate="tanh")
        a = self.drop1(a, token_offset, batch)
        b = self.w2(a)
        b = self.drop2(b, token_offset, batch)
        return x_shard + b


def clone_weights(src: nn.Module, dst: nn.Module) -> None:
    """Copy parameters (and nothing else) so two blocks start identical."""
    with torch.no_grad():
        for p_src, p_dst in zip(src.parameters(), dst.parameters()):
            p_dst.copy_(p_src)
