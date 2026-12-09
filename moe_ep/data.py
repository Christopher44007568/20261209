"""Deterministic data source.

A sample is a pure function of its global token id, so the data is
identical no matter how tokens are sharded across workers.  Each rank
can materialise the full canonical microbatch cheaply; the shard layout
only decides which rows a rank *owns* for the router/dispatch stage.
"""

from __future__ import annotations

import numpy as np


def _generator(seed: int, stream: int) -> np.random.Generator:
    return np.random.Generator(np.random.PCG64([seed, stream]))


def microbatch_ids(step: int, microbatch: int, n_tokens: int) -> np.ndarray:
    """Global token ids for one microbatch, canonical (sorted) order."""
    base = (step * 1_000_003 + microbatch) * n_tokens
    return base + np.arange(n_tokens, dtype=np.int64)


def generate(step: int, microbatch: int, n_tokens: int, d_model: int,
             vocab: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Return (x, y) for a full microbatch in canonical token-id order.

    x: (n_tokens, d_model) float64 inputs
    y: (n_tokens,) int64 targets in [0, vocab)
    """
    ids = microbatch_ids(step, microbatch, n_tokens)
    stream = int(ids[0]) % (2**63 - 1)
    gen = _generator(seed, stream)
    x = gen.standard_normal((n_tokens, d_model), dtype=np.float64)
    y = gen.integers(0, vocab, size=n_tokens, dtype=np.int64)
    return x, y


def shard_of(token_ids: np.ndarray, n_shards: int, order: str,
             n_tokens: int) -> np.ndarray:
    """Map global token ids -> shard (rank) index.

    The mapping is a pure function of the token id and the layout name;
    every rank can compute it for every token, which is what makes
    all-gather sizing deterministic.
    """
    pos = token_ids % n_tokens  # position inside the microbatch
    if order == "contiguous":
        per = (n_tokens + n_shards - 1) // n_shards
        return np.minimum(pos // per, n_shards - 1)
    if order == "strided":
        return pos % n_shards
    if order == "reversed":
        per = (n_tokens + n_shards - 1) // n_shards
        rev = n_tokens - 1 - pos
        return np.minimum(rev // per, n_shards - 1)
    raise ValueError(f"unknown shard order: {order}")
