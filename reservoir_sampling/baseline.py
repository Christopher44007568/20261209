"""Classic Algorithm R reservoir sampling (the throughput baseline).

Every incoming element after the reservoir is full consumes one uniform random
number and one modular index draw.  This is the straightforward textbook
implementation against which :class:`~reservoir_sampling.sampler.ReservoirSampler`
is benchmarked.
"""

from __future__ import annotations

from typing import Iterable

from .prng import SplitMix64


class BaselineReservoirSampler:
    """Reference Algorithm R sampler with the same public surface."""

    __slots__ = ("capacity", "_rng", "_seen", "_reservoir")

    def __init__(self, capacity: int, seed: int) -> None:
        if capacity < 0:
            raise ValueError("capacity must be non-negative")
        self.capacity = capacity
        self._rng = SplitMix64(seed)
        self._seen = 0
        self._reservoir: list = []

    @property
    def seen(self) -> int:
        return self._seen

    def add_many(self, chunk: Iterable) -> None:
        k = self.capacity
        if k == 0:
            for _item in chunk:
                self._seen += 1
            return
        reservoir = self._reservoir
        rng = self._rng
        for item in chunk:
            index = self._seen
            if index < k:
                reservoir.append(item)
            else:
                slot = rng.next_index(index + 1)
                if slot < k:
                    reservoir[slot] = item
            self._seen = index + 1

    def add(self, item) -> None:
        self.add_many((item,))

    def sample(self) -> list:
        return list(self._reservoir)
