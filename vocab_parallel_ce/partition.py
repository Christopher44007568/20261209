"""Vocabulary sharding utilities.

A :class:`VocabPartition` describes how a vocabulary of ``vocab_size`` classes
is split into contiguous row-blocks, one per worker.  Shard sizes are fully
arbitrary: wildly uneven ("long/short") shards and zero-width ("empty") shards
are both legal, which is what the correctness tests exercise.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple


@dataclass(frozen=True)
class VocabPartition:
    """Contiguous block partition of a vocabulary across workers."""

    vocab_size: int
    shard_sizes: Tuple[int, ...]

    def __post_init__(self) -> None:
        if self.vocab_size < 1:
            raise ValueError("vocab_size must be >= 1")
        if len(self.shard_sizes) < 1:
            raise ValueError("at least one shard is required")
        if any(size < 0 for size in self.shard_sizes):
            raise ValueError("shard sizes must be non-negative")
        if sum(self.shard_sizes) != self.vocab_size:
            raise ValueError(
                f"shard sizes {self.shard_sizes} do not sum to vocab_size={self.vocab_size}"
            )
        offsets = []
        start = 0
        for size in self.shard_sizes:
            offsets.append((start, start + size))
            start += size
        object.__setattr__(self, "_offsets", tuple(offsets))

    @property
    def world_size(self) -> int:
        return len(self.shard_sizes)

    def shard_range(self, rank: int) -> Tuple[int, int]:
        """Return the ``[start, end)`` global class-id range owned by ``rank``."""
        if not 0 <= rank < self.world_size:
            raise IndexError(f"rank {rank} out of range for {self.world_size} shards")
        return self._offsets[rank]

    @classmethod
    def balanced(cls, vocab_size: int, world_size: int) -> "VocabPartition":
        """Even split; the first ``vocab_size % world_size`` shards get one extra."""
        if world_size < 1:
            raise ValueError("world_size must be >= 1")
        base, remainder = divmod(vocab_size, world_size)
        sizes = tuple(base + (1 if rank < remainder else 0) for rank in range(world_size))
        return cls(vocab_size, sizes)
