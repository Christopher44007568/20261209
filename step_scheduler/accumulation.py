"""Accumulation-boundary rules and deterministic window planning."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, List, Sequence


@dataclass(frozen=True)
class AccumulationRule:
    """Boundary policy for dynamic micro-batches.

    ``microbatches`` closes after exactly ``limit`` atomic micro-batches.
    ``samples`` closes at the first micro-batch boundary whose cumulative
    sample count reaches ``limit``; a micro-batch is never split or merged.
    The final incomplete window is always flushed by ``StepScheduler.finish``.
    """

    mode: str
    limit: int

    def __post_init__(self) -> None:
        if self.mode not in ("microbatches", "samples"):
            raise ValueError("mode must be 'microbatches' or 'samples'")
        if self.limit < 1:
            raise ValueError("accumulation limit must be >= 1")

    @classmethod
    def microbatches(cls, count: int) -> "AccumulationRule":
        return cls("microbatches", int(count))

    @classmethod
    def samples(cls, sample_count: int) -> "AccumulationRule":
        return cls("samples", int(sample_count))

    def is_boundary(self, pending_microbatches: int, pending_samples: int) -> bool:
        if self.mode == "microbatches":
            return pending_microbatches >= self.limit
        return pending_samples >= self.limit

    @staticmethod
    def _sample_count(item: Any) -> int:
        if isinstance(item, dict):
            return int(item.get("sample_count", 0))
        return int(getattr(item, "sample_count", 0))

    def plan_windows(self, specs: Sequence[Any]) -> List[List[Any]]:
        """Plan the same atomic windows used by the scheduler."""
        windows: List[List[Any]] = []
        current: List[Any] = []
        current_samples = 0

        for spec in specs:
            current.append(spec)
            current_samples += self._sample_count(spec)
            if self.is_boundary(len(current), current_samples):
                windows.append(current)
                current = []
                current_samples = 0

        if current:
            windows.append(current)
        return windows
