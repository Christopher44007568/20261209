"""Public result types and status values."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Hashable, Iterator

from .rng import resample_indices


class BootstrapStatus(str, Enum):
    OK = "ok"
    EMPTY_SAMPLE = "empty_sample"
    SINGLE_SAMPLE = "single_sample"
    EMPTY_BATCH = "empty_batch"


@dataclass(frozen=True, slots=True)
class BootstrapResult:
    """One metric's confidence interval and deterministic identity."""

    status: BootstrapStatus
    lower: float | None
    upper: float | None
    confidence: float
    seed: int
    resamples: int
    sample_size: int
    sample_id: Hashable = 0
    method: str = "percentile"

    @property
    def interval(self) -> tuple[float, float] | None:
        if self.lower is None or self.upper is None:
            return None
        return (self.lower, self.upper)

    @property
    def resample_ids(self) -> range:
        """Stable ids for bootstrap samples; no per-sample memory is used."""
        return range(self.resamples)

    def sample_indices(self, resample_id: int) -> tuple[int, ...]:
        """Return the stable index plan behind one bootstrap sample."""
        if self.sample_size == 0:
            raise ValueError("an empty sample has no resample indices")
        if not 0 <= resample_id < self.resamples:
            raise IndexError("resample_id is outside this result")
        return resample_indices(self.sample_size, resample_id, self.seed)

    def to_dict(self) -> dict[str, object]:
        return {
            "status": self.status.value,
            "lower": self.lower,
            "upper": self.upper,
            "interval": self.interval,
            "confidence": self.confidence,
            "seed": self.seed,
            "resamples": self.resamples,
            "sample_size": self.sample_size,
            "sample_id": self.sample_id,
            "method": self.method,
        }


@dataclass(frozen=True, slots=True)
class BatchBootstrapResult:
    """A deterministic batch of independent metric intervals."""

    status: BootstrapStatus
    results: tuple[BootstrapResult, ...]
    sample_ids: tuple[Hashable, ...]

    def __iter__(self) -> Iterator[BootstrapResult]:
        return iter(self.results)

    def __len__(self) -> int:
        return len(self.results)

    def __getitem__(self, key: int | Hashable) -> BootstrapResult:
        if isinstance(key, int):
            return self.results[key]
        return {result.sample_id: result for result in self.results}[key]

    @property
    def intervals(self) -> tuple[tuple[float, float] | None, ...]:
        return tuple(result.interval for result in self.results)

    def by_sample_id(self) -> dict[Hashable, BootstrapResult]:
        return {result.sample_id: result for result in self.results}

    def to_dict(self) -> dict[str, object]:
        return {
            "status": self.status.value,
            "sample_ids": self.sample_ids,
            "results": [result.to_dict() for result in self.results],
        }
