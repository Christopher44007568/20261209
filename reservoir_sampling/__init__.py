"""Deterministic, chunk-agnostic reservoir sampling.

The public entry points are :class:`ReservoirSampler` (Algorithm L, the
optimized implementation) and :class:`BaselineReservoirSampler` (classic
Algorithm R, kept as the throughput baseline).
"""

from .sampler import ReservoirSampler, reservoir_sample
from .baseline import BaselineReservoirSampler

__all__ = [
    "ReservoirSampler",
    "BaselineReservoirSampler",
    "reservoir_sample",
]
