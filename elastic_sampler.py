"""Elastic distributed sampler with deterministic order and resumability.

Design:
- A fixed global permutation of [0, dataset_size) per epoch, computed lazily
  via a Feistel cipher with cycle-walking. O(1) per index, no materialization,
  so preparation time is independent of dataset size.
- The permuted stream is split into fixed-size chunks. Chunk ``c`` is assigned
  to worker ``c % num_workers``. Changing the worker count only re-partitions
  the *remaining* chunks; the sample set for the epoch never changes.
- A checkpoint records (epoch, num_workers, per-rank consumed chunk counts),
  which exactly reconstructs the consumed chunk set. Resuming with any worker
  count skips consumed chunks: no duplicates, no losses, 100% coverage.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field
from typing import Dict, Iterator, List, Optional

_MASK64 = (1 << 64) - 1
_GOLDEN = 0x9E3779B97F4A7C15


def _derive_round_keys(seed: int, epoch: int, rounds: int) -> List[int]:
    """Derive per-round 64-bit keys from (seed, epoch) via SHA-256."""
    keys: List[int] = []
    counter = 0
    while len(keys) < rounds:
        digest = hashlib.sha256(
            b"elastic-sampler" + seed.to_bytes(8, "little", signed=False)
            + epoch.to_bytes(8, "little", signed=False)
            + counter.to_bytes(4, "little")
        ).digest()
        for off in range(0, 32, 8):
            keys.append(int.from_bytes(digest[off:off + 8], "little"))
            if len(keys) == rounds:
                break
        counter += 1
    return keys


class FeistelPermutation:
    """Bijection on [0, size) via a Feistel network with cycle-walking.

    Construction is O(rounds); mapping one index costs O(rounds) as well.
    Nothing is materialized, so setup takes microseconds regardless of size.
    """

    __slots__ = ("size", "bits", "half_bits", "half_mask", "keys")

    ROUNDS = 8

    def __init__(self, size: int, seed: int, epoch: int) -> None:
        if size <= 0:
            raise ValueError("size must be positive")
        self.size = size
        bits = max(2, (size - 1).bit_length())
        if bits % 2 == 1:
            bits += 1  # balanced halves; cycle-walking absorbs the padding
        self.bits = bits
        self.half_bits = bits // 2
        self.half_mask = (1 << self.half_bits) - 1
        self.keys = _derive_round_keys(seed, epoch, self.ROUNDS)

    def _round_function(self, value: int, key: int) -> int:
        mixed = (value ^ key) & _MASK64
        mixed = (mixed * _GOLDEN) & _MASK64
        mixed ^= mixed >> 29
        mixed = (mixed * _GOLDEN) & _MASK64
        mixed ^= mixed >> 32
        return mixed & self.half_mask

    def _feistel(self, x: int) -> int:
        left = (x >> self.half_bits) & self.half_mask
        right = x & self.half_mask
        for key in self.keys:
            left, right = right, left ^ self._round_function(right, key)
        return (left << self.half_bits) | right

    def map(self, index: int) -> int:
        """Map ``index`` in [0, size) to its permuted position in [0, size)."""
        if not 0 <= index < self.size:
            raise IndexError(index)
        value = self._feistel(index)
        while value >= self.size:  # cycle-walking
            value = self._feistel(value)
        return value


@dataclass
class SamplerCheckpoint:
    """Compact, exact record of consumed chunks for one epoch.

    ``segments`` is a list of ``(num_workers, counts)`` pairs. A segment
    means: under ``num_workers`` workers, rank ``i`` consumed its first
    ``counts[i]`` chunks, i.e. chunks ``i, i+W, ..., i+(counts[i]-1)*W``.

    One segment is appended per worker-count change (a rare event), so the
    checkpoint stays tiny while remaining exact for any resize history.
    Membership test is O(#segments) and needs no set expansion.
    """

    epoch: int
    segments: List[tuple[int, List[int]]] = field(default_factory=list)

    def __contains__(self, chunk_id: int) -> bool:
        for num_workers, counts in self.segments:
            rank = chunk_id % num_workers
            if chunk_id // num_workers < counts[rank]:
                return True
        return False

    def to_dict(self) -> Dict:
        return {
            "epoch": self.epoch,
            "segments": [[w, list(counts)] for w, counts in self.segments],
        }

    @classmethod
    def from_dict(cls, data: Dict) -> "SamplerCheckpoint":
        segments = []
        for w, counts in data["segments"]:
            w = int(w)
            padded = [int(c) for c in counts] + [0] * (w - len(counts))
            segments.append((w, padded))
        return cls(
            epoch=int(data["epoch"]),
            segments=segments,
        )

    @classmethod
    def record(
        cls,
        epoch: int,
        num_workers: int,
        consumed_per_rank: List[int],
        previous: Optional["SamplerCheckpoint"] = None,
    ) -> "SamplerCheckpoint":
        """Build a checkpoint, merging with ``previous`` when possible.

        Same-worker-count segments merge by elementwise max (union of
        prefixes is a prefix); otherwise a new segment is appended.
        """
        counts = list(consumed_per_rank) + [0] * (num_workers - len(consumed_per_rank))
        if previous is not None and previous.epoch == epoch:
            segments = [(w, list(c)) for w, c in previous.segments]
            if segments and segments[-1][0] == num_workers:
                old = segments[-1][1]
                segments[-1] = (num_workers, [max(a, b) for a, b in zip(old, counts)])
            else:
                segments.append((num_workers, counts))
            return cls(epoch=epoch, segments=segments)
        return cls(epoch=epoch, segments=[(num_workers, counts)])


class ElasticDistributedSampler:
    """Deterministic, elastic, resumable distributed sampler.

    The global sample order for an epoch is a pure function of
    ``(seed, epoch, dataset_size)`` and never depends on the worker count,
    so coverage and order reproduce 100% across restarts and resizes, and
    the sample set of an epoch is invariant under worker-count changes.
    """

    def __init__(self, dataset_size: int, seed: int = 0, chunk_size: int = 1):
        if dataset_size <= 0:
            raise ValueError("dataset_size must be positive")
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        self.dataset_size = dataset_size
        self.seed = seed
        self.chunk_size = chunk_size
        self.num_chunks = math.ceil(dataset_size / chunk_size)
        self._permutations: Dict[int, FeistelPermutation] = {}

    def _permutation(self, epoch: int) -> FeistelPermutation:
        perm = self._permutations.get(epoch)
        if perm is None:
            perm = FeistelPermutation(self.dataset_size, self.seed, epoch)
            self._permutations[epoch] = perm
        return perm

    def chunk_indices(self, epoch: int, chunk_id: int) -> List[int]:
        """Global sample indices of one chunk, in deterministic order."""
        if not 0 <= chunk_id < self.num_chunks:
            raise IndexError(chunk_id)
        perm = self._permutation(epoch)
        start = chunk_id * self.chunk_size
        stop = min(start + self.chunk_size, self.dataset_size)
        return [perm.map(position) for position in range(start, stop)]

    @staticmethod
    def _segment_next_unconsumed(
        segment: tuple[int, List[int]],
        rank: int,
        num_workers: int,
        candidate: int,
    ) -> int:
        """First chunk >= ``candidate`` owned by ``rank`` that ``segment``
        does not record as consumed.

        Within one segment (old worker count ``w``), rank's chunk sequence
        ``rank, rank+W', ...`` cycles through ``w/g`` residue classes mod
        ``w`` (``g = gcd(w, W')``). Each class has its own consumed prefix,
        so the answer is the minimum over classes of the first
        past-the-prefix position, located exactly via CRT. Cost is
        O(w/g) -- proportional to a worker count, never to dataset size.
        """
        w, counts = segment
        g = math.gcd(w, num_workers)
        n_red = num_workers // g
        lcm = w * n_red
        inv = pow(w // g, -1, n_red) if n_red > 1 else 0
        best: Optional[int] = None
        for res in range(rank % g, w, g):
            target = res + counts[res] * w  # first unconsumed in this class
            floor = candidate if candidate > target else target
            if n_red == 1:
                base = res
            else:
                t = (((rank - res) // g) * inv) % n_red
                base = res + w * t  # smallest c>=0: c≡rank (mod W'), c≡res (mod w)
            chunk_id = base + lcm * (-((base - floor) // lcm))
            if best is None or chunk_id < best:
                best = chunk_id
        assert best is not None
        return best

    def _first_unconsumed(
        self,
        rank: int,
        num_workers: int,
        checkpoint: SamplerCheckpoint,
    ) -> int:
        """First chunk owned by ``rank`` not recorded in ``checkpoint``.

        Iterates per-segment CRT jumps to a fixed point. Each jump lands on
        a position unconsumed by one more segment, so convergence takes a
        handful of iterations for any realistic resize history.
        """
        candidate = rank
        while True:
            nxt = candidate
            for segment in checkpoint.segments:
                jumped = self._segment_next_unconsumed(
                    segment, rank, num_workers, candidate
                )
                if jumped > nxt:
                    nxt = jumped
            if nxt == candidate:
                return candidate
            candidate = nxt

    def iter_indices(
        self,
        epoch: int,
        num_workers: int,
        rank: int,
        checkpoint: Optional[SamplerCheckpoint] = None,
    ) -> Iterator[int]:
        """Yield this worker's remaining sample indices, in order.

        Chunks recorded in ``checkpoint`` are skipped individually, so the
        union over all workers of (already consumed + yielded here) is
        exactly the epoch's sample set, for any old/new worker counts.
        """
        if not 0 <= rank < num_workers:
            raise ValueError("rank out of range")
        active = checkpoint if checkpoint is not None and checkpoint.epoch == epoch else None
        if active is None or not active.segments:
            chunk_ids = range(rank, self.num_chunks, num_workers)
        else:
            start = self._first_unconsumed(rank, num_workers, active)
            chunk_ids = (
                c for c in range(start, self.num_chunks, num_workers)
                if c not in active
            )
        for chunk_id in chunk_ids:
            yield from self.chunk_indices(epoch, chunk_id)
