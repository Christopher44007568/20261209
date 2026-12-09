"""Resumable sampler that remembers its position across epochs."""

from __future__ import annotations

from typing import Any, Iterator

import torch


class ResumableSampler:
    """Map-style sampler with a checkpointer-friendly state.

    The sampler owns the shuffle order of every epoch and tracks how many
    items have already been consumed in the current epoch. On resume the
    consumed prefix is skipped without drawing any new random numbers, so
    the replayed stream is identical to the uninterrupted one.

    Parameters
    ----------
    data_source:
        Sized dataset; only ``len(data_source)`` is used.
    seed:
        Base seed. Epoch ``e`` uses ``seed + e`` as its permutation seed,
        which keeps every epoch reproducible independently.
    shuffle:
        When false, indices are yielded in natural order.
    rank, world_size:
    Optional sharding for distributed data-parallel training. Each rank
        deterministically owns a strided subset of every permutation.
    """

    def __init__(
        self,
        data_source: object,
        seed: int = 0,
        shuffle: bool = True,
        rank: int = 0,
        world_size: int = 1,
    ) -> None:
        if not hasattr(data_source, "__len__"):
            raise TypeError("data_source must be a sized object")
        if world_size < 1 or rank < 0 or rank >= world_size:
            raise ValueError("invalid rank/world_size combination")
        self.num_samples_total = len(data_source)
        self.seed = int(seed)
        self.shuffle = bool(shuffle)
        self.rank = rank
        self.world_size = world_size
        self.epoch = 0
        self._offset = 0
        self._indices: list[int] = []
        self._build_epoch(0)

    def _build_epoch(self, epoch: int) -> None:
        if self.shuffle:
            generator = torch.Generator()
            generator.manual_seed(self.seed + epoch)
            permutation = torch.randperm(
                self.num_samples_total, generator=generator
            ).tolist()
        else:
            permutation = list(range(self.num_samples_total))
        if self.world_size > 1:
            permutation = permutation[self.rank :: self.world_size]
        self._indices = permutation
        self.epoch = epoch
        self._offset = 0

    @property
    def num_samples(self) -> int:
        """Number of items this rank draws in one full epoch."""
        return len(self._indices)

    def state_dict(self) -> dict[str, Any]:
        return {
            "seed": self.seed,
            "shuffle": self.shuffle,
            "rank": self.rank,
            "world_size": self.world_size,
            "epoch": self.epoch,
            "offset": self._offset,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.seed = state["seed"]
        self.shuffle = state["shuffle"]
        self.rank = state["rank"]
        self.world_size = state["world_size"]
        self._build_epoch(state["epoch"])
        offset = state["offset"]
        if offset > len(self._indices):
            raise ValueError("checkpoint offset exceeds epoch length")
        self._offset = offset

    def __iter__(self) -> Iterator[int]:
        while True:
            while self._offset < len(self._indices):
                index = self._indices[self._offset]
                self._offset += 1
                yield index
            self._build_epoch(self.epoch + 1)

    def __len__(self) -> int:
        return self.num_samples

    def progress(self) -> tuple[int, int]:
        """Return ``(consumed_in_epoch, epoch_length)`` for this rank."""
        return self._offset, len(self._indices)

    def step_progress(self, batch_size: int) -> tuple[int, int]:
        """Return ``(completed_steps, steps_per_epoch)`` for a batch size."""
        _, epoch_length = self.progress()
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        steps_per_epoch = (epoch_length + batch_size - 1) // batch_size
        completed = self._offset // batch_size
        return completed, steps_per_epoch
