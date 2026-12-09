"""Vocabulary sharding description.

A :class:`VocabPartition` splits a vocabulary of ``vocab_size`` classes into
contiguous row-blocks, one per worker rank.  Shard widths are arbitrary:
wildly uneven shards and zero-width ("empty") shards are both legal.  The
loss never assumes that every shard owns at least one class.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence, Tuple


@dataclass(frozen=True)
class VocabPartition:
    """Contiguous block partition of a vocabulary across workers.

    Parameters
    ----------
    vocab_size:
        Total number of classes ``C``.
    shard_sizes:
        Width of the class block owned by each rank.  Entries may be zero
        (empty shards); they must be non-negative and sum to ``vocab_size``.
    """

    vocab_size: int
    shard_sizes: Tuple[int, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.vocab_size, int) or self.vocab_size < 1:
            raise ValueError("vocab_size must be a positive integer")
        sizes = tuple(int(size) for size in self.shard_sizes)
        if len(sizes) < 1:
            raise ValueError("at least one shard is required")
        if any(size < 0 for size in sizes):
            raise ValueError("shard sizes must be non-negative")
        if sum(sizes) != self.vocab_size:
            raise ValueError(
                f"shard sizes {sizes} do not sum to vocab_size={self.vocab_size}"
            )
        offsets = []
        start = 0
        for size in sizes:
            offsets.append((start, start + size))
            start += size
        object.__setattr__(self, "shard_sizes", sizes)
        object.__setattr__(self, "_offsets", tuple(offsets))

    @property
    def world_size(self) -> int:
        """Number of shards (ranks) in the partition."""
        return len(self.shard_sizes)

    def shard_range(self, rank: int) -> Tuple[int, int]:
        """Return the half-open global class-id range ``[start, end)`` for ``rank``."""
        if not 0 <= rank < self.world_size:
            raise IndexError(
                f"rank {rank} out of range for {self.world_size} shards"
            )
        return self._offsets[rank]

    @classmethod
    def balanced(
        cls, vocab_size: int, world_size: int
    ) -> "VocabPartition":
        """Even contiguous split; the first ``vocab_size % world_size`` shards
        receive one extra class (e.g. ``C=10, W=4`` -> ``(3, 3, 2, 2)``).
        """
        if world_size < 1:
            raise ValueError("world_size must be >= 1")
        base, remainder = divmod(int(vocab_size), int(world_size))
        sizes = tuple(
            base + (1 if rank < remainder else 0) for rank in range(world_size)
        )
        return cls(vocab_size, sizes)

    @classmethod
    def from_ranges(
        cls, vocab_size: int, ranges: Sequence[Tuple[int, int]]
    ) -> "VocabPartition":
        """Build a partition from explicit ``[start, end)`` ranges."""
        sizes = tuple(end - start for start, end in ranges)
        return cls(vocab_size, sizes)
