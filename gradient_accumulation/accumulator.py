"""Gradient accumulator with exact full-batch normalization semantics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from .model import MLP, Params
from .optimizer import SGD


@dataclass(frozen=True)
class AccumulationResult:
    """Statistics for one accumulated chunk or one split batch."""

    samples: int
    segments: int
    loss_sum: float

    @property
    def mean_loss(self) -> float:
        return self.loss_sum / self.samples


def _segment_slices(n_samples: int, num_segments: int) -> list[slice]:
    if num_segments <= 0:
        raise ValueError("num_segments must be positive")
    if num_segments > n_samples:
        raise ValueError("num_segments cannot exceed the number of samples")
    base, remainder = divmod(n_samples, num_segments)
    slices: list[slice] = []
    start = 0
    for index in range(num_segments):
        stop = start + base + (1 if index < remainder else 0)
        slices.append(slice(start, stop))
        start = stop
    return slices


class GradientAccumulator:
    """Accumulate sum-loss gradients, then normalize and update once.

    ``accumulate`` accepts independent micro-batches.  ``accumulate_batch``
    splits one batch into ``num_segments`` contiguous parts and feeds them
    through the same path.  Both forms accumulate sample counts as well, so an
    uneven final segment cannot bias the update.
    """

    def __init__(
        self,
        model: MLP,
        optimizer: SGD,
        num_segments: int = 4,
    ):
        if num_segments <= 0:
            raise ValueError("num_segments must be positive")
        if optimizer.params is not model.params:
            raise ValueError("optimizer must be bound to the accumulator model parameters")
        self.model = model
        self.optimizer = optimizer
        self.num_segments = int(num_segments)
        self._grads = model.zero_grads()
        self._pending_samples = 0
        self._pending_segments = 0
        self._pending_loss_sum = 0.0
        self.last_step_loss: float | None = None
        self.last_step_samples: int | None = None
        self.update_count = 0

    @property
    def pending_samples(self) -> int:
        return self._pending_samples

    @property
    def pending_segments(self) -> int:
        return self._pending_segments

    @property
    def ready(self) -> bool:
        return self._pending_samples > 0

    def zero_grad(self) -> None:
        self._grads = self.model.zero_grads()
        self._pending_samples = 0
        self._pending_segments = 0
        self._pending_loss_sum = 0.0

    def accumulate(
        self,
        inputs: Sequence[Sequence[float]],
        targets: Sequence[Sequence[float]],
    ) -> AccumulationResult:
        """Add one micro-batch expressed with sum-loss gradient semantics."""
        if len(inputs) == 0:
            raise ValueError("cannot accumulate an empty micro-batch")
        loss_sum, grads = self.model.loss_and_grad_sum(inputs, targets)
        self._grads.add_(grads)
        n_samples = len(inputs)
        self._pending_samples += n_samples
        self._pending_segments += 1
        self._pending_loss_sum += loss_sum
        return AccumulationResult(
            samples=n_samples,
            segments=1,
            loss_sum=loss_sum,
        )

    def accumulate_batch(
        self,
        inputs: Sequence[Sequence[float]],
        targets: Sequence[Sequence[float]],
        num_segments: int | None = None,
    ) -> AccumulationResult:
        """Split one batch into segments and accumulate their gradient sums."""
        if len(inputs) != len(targets):
            raise ValueError("inputs and targets must contain the same number of samples")
        if len(inputs) == 0:
            raise ValueError("cannot accumulate an empty batch")
        segments = self.num_segments if num_segments is None else int(num_segments)
        total_loss = 0.0
        for part in _segment_slices(len(inputs), segments):
            result = self.accumulate(inputs[part], targets[part])
            total_loss += result.loss_sum
        return AccumulationResult(
            samples=len(inputs),
            segments=segments,
            loss_sum=total_loss,
        )

    def normalized_grads(self) -> Params:
        """Return the current sum-gradient divided by accumulated samples."""
        if self._pending_samples == 0:
            raise ValueError("no samples have been accumulated")
        grads = self._grads.clone()
        grads.scale_(1.0 / self._pending_samples)
        return grads

    def step(self) -> float:
        """Normalize by total samples, apply one optimizer update, and reset."""
        if self._pending_samples == 0:
            raise ValueError("cannot step without accumulated samples")
        mean_loss = self._pending_loss_sum / self._pending_samples
        samples = self._pending_samples
        self.optimizer.step(self.normalized_grads())
        self.update_count += 1
        self.last_step_loss = mean_loss
        self.last_step_samples = samples
        self.zero_grad()
        return mean_loss
