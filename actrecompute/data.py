"""Deterministic synthetic batches.

A batch is a pure function of ``(seed, step)``.  Consequently an interrupted
run can restart at a persisted step without consuming hidden global RNG state
and without changing the sample sequence.
"""

from __future__ import annotations

import random

from .config import ModelConfig
from .tensorops import Matrix, random_matrix


def batch_for_step(config: ModelConfig, step: int) -> tuple[Matrix, Matrix]:
    if step < 0:
        raise ValueError("step must be non-negative")
    rng = random.Random((config.seed * 1_000_003 + step * 97_471) & 0xFFFFFFFFFFFFFFFF)
    batch_size = config.batch_size
    width = config.width
    inputs = random_matrix(batch_size, width, rng, scale=0.35)
    targets = random_matrix(batch_size, width, rng, scale=0.8)
    return inputs, targets
