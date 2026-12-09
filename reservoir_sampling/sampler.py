"""Chunk-agnostic reservoir sampling via Algorithm L.

Algorithm L (Li, 1994) keeps the standard reservoir-sampling inclusion
probability ``k / n`` while only touching ``O(k * (1 + log(n / k)))`` items
with random numbers instead of one draw per item.  All randomness comes from a
single seeded :class:`~reservoir_sampling.prng.SplitMix64` stream whose state
is advanced purely by the count of processed elements, so feeding the same
logical stream in different chunk shapes yields the exact same sample.
"""

from __future__ import annotations

from math import log, log1p
from sys import float_info
from typing import Iterable, Sequence

from .prng import SplitMix64


class ReservoirSampler:
    """Fixed-size reservoir with deterministic, reproducible sampling.

    Parameters
    ----------
    capacity:
        Maximum sample size ``k``.
    seed:
        Integer seed.  Two samplers with the same seed observe identical
        random decisions, independent of chunk boundaries.
    """

    __slots__ = ("capacity", "_rng", "_seen", "_reservoir", "_w", "_next_swap")

    def __init__(self, capacity: int, seed: int) -> None:
        if capacity < 0:
            raise ValueError("capacity must be non-negative")
        self.capacity = capacity
        self._rng = SplitMix64(seed)
        self._seen = 0
        self._reservoir: list = []
        self._w = 1.0
        self._next_swap = -1  # absolute index of the next replacement

    @property
    def seen(self) -> int:
        """Number of elements offered to the sampler so far."""
        return self._seen

    def add_many(self, chunk: Iterable) -> None:
        """Offer one chunk of the logical stream.

        ``chunk`` may be any iterable; sized sequences additionally use a
        bulk-skip fast path.  Calling this repeatedly with pieces of one
        stream is equivalent to calling it once with the whole stream.
        """
        if self.capacity == 0:
            for _item in chunk:
                self._seen += 1
            return
        if isinstance(chunk, Sequence) and not isinstance(chunk, (str, bytes)):
            self._add_sequence(chunk)
        else:
            self._add_iterable(chunk)

    def add(self, item) -> None:
        """Offer a single element."""
        self.add_many((item,))

    def sample(self) -> list:
        """Return a copy of the current reservoir (insertion order)."""
        return list(self._reservoir)

    def _add_iterable(self, chunk: Iterable) -> None:
        rng = self._rng
        k = self.capacity
        reservoir = self._reservoir
        for item in chunk:
            index = self._seen
            if index < k:
                reservoir.append(item)
                if len(reservoir) == k:
                    self._w = self._draw_w()
                    self._next_swap = k - 1 + self._draw_gap()
            elif index == self._next_swap:
                reservoir[rng.next_index(k)] = item
                self._w = max(self._w * self._draw_w(), float_info.min)
                self._next_swap = index + self._draw_gap()
            self._seen = index + 1

    def _add_sequence(self, chunk: Sequence) -> None:
        rng = self._rng
        k = self.capacity
        reservoir = self._reservoir
        pos = 0
        size = len(chunk)
        start = self._seen  # absolute stream index of chunk[0]

        # 1. Fill the reservoir from the first k elements of the stream.
        while len(reservoir) < k and pos < size:
            reservoir.append(chunk[pos])
            pos += 1
            self._seen += 1
        if self._next_swap < 0 and len(reservoir) == k:
            self._w = self._draw_w()
            self._next_swap = k - 1 + self._draw_gap()

        # 2. Jump directly between replacement indices; skipped elements are
        #    counted without any per-item work.
        while pos < size:
            swap_pos = self._next_swap - start
            if swap_pos >= size:
                break
            reservoir[rng.next_index(k)] = chunk[swap_pos]
            self._seen = start + swap_pos + 1
            pos = swap_pos + 1
            self._w = max(self._w * self._draw_w(), float_info.min)
            self._next_swap = start + swap_pos + self._draw_gap()

        self._seen = start + size

    def _draw_w(self) -> float:
        return self._rng.next_unit() ** (1.0 / self.capacity)

    def _draw_gap(self) -> int:
        u = self._rng.next_unit()
        return int(log(u) / log1p(-self._w)) + 1


def reservoir_sample(stream: Iterable, capacity: int, seed: int) -> list:
    """Convenience wrapper: sample ``capacity`` items from ``stream``."""
    sampler = ReservoirSampler(capacity, seed)
    sampler.add_many(stream)
    return sampler.sample()
