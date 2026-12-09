"""Configuration for the expert-parallel MoE pipeline."""

from __future__ import annotations

import math
from dataclasses import dataclass, asdict


@dataclass(frozen=True)
class Config:
    # Model shape.
    d_model: int = 32
    n_experts: int = 8
    d_hidden: int = 48
    vocab: int = 16
    top_k: int = 2
    capacity_factor: float = 1.0

    # Data / training.
    tokens_per_microbatch: int = 128
    microbatches: int = 2
    steps: int = 2
    lr: float = 0.01
    seed: int = 1234

    # Parallelism.
    workers: int = 1
    # token->shard layout: "contiguous" | "strided" | "reversed"
    shard_order: str = "contiguous"

    def __post_init__(self) -> None:
        if self.n_experts % max(self.workers, 1) != 0:
            raise ValueError("n_experts must be divisible by workers")
        if not 1 <= self.top_k <= self.n_experts:
            raise ValueError("bad top_k")
        if self.capacity_factor <= 0:
            raise ValueError("bad capacity_factor")

    @property
    def tokens_per_step(self) -> int:
        return self.tokens_per_microbatch * self.microbatches

    @property
    def experts_per_worker(self) -> int:
        return self.n_experts // max(self.workers, 1)

    def capacity(self) -> int:
        """Per-expert token-slot capacity for one microbatch.

        Depends only on the *global* token count, never on the shard
        layout, so it is identical for any worker count / shard order.
        """
        n = self.tokens_per_microbatch
        ideal = n * self.top_k / self.n_experts
        return max(1, math.ceil(self.capacity_factor * ideal))

    def to_dict(self) -> dict:
        return asdict(self)
