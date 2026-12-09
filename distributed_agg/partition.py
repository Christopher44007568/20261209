"""Data sharding helpers, including deliberately uneven shards."""

from __future__ import annotations

import numpy as np


def uneven_shard_sizes(n_samples: int, n_workers: int, seed: int = 0) -> list:
    """Random positive shard sizes summing to ``n_samples``.

    Sizes are drawn from a jittered uniform allocation so workers end
    up with clearly different sample counts (the scenario this package
    is built for).
    """
    if n_workers < 1:
        raise ValueError("n_workers must be >= 1")
    if n_samples < n_workers:
        raise ValueError("need at least one sample per worker")
    rng = np.random.default_rng(seed)
    weights = rng.uniform(0.25, 1.0, size=n_workers)
    raw = weights / weights.sum() * n_samples
    sizes = np.maximum(np.floor(raw).astype(np.int64), 1)
    # Distribute the remainder so sizes sum exactly to n_samples.
    remainder = n_samples - int(sizes.sum())
    order = np.argsort(-(raw - np.floor(raw)), kind="stable")
    for i in range(remainder):
        sizes[order[i % n_workers]] += 1
    return [int(s) for s in sizes]


def shard_slices(sizes: list) -> list:
    """Convert shard sizes to consecutive [start, stop) slices."""
    slices = []
    start = 0
    for size in sizes:
        slices.append(slice(start, start + size))
        start += size
    return slices
