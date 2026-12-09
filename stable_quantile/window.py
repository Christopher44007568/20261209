from __future__ import annotations

import bisect
import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

DEFAULT_PERCENTILES: tuple[float, ...] = (
    0.01,
    0.05,
    0.10,
    0.25,
    0.50,
    0.75,
    0.90,
    0.95,
    0.99,
)


class QuantileError(ValueError):
    """Raised when a quantile request or summary configuration is invalid."""


def as_finite_float(value: object) -> float:
    """Convert a numeric sample to float64 and reject non-finite values."""
    if isinstance(value, bool):
        raise QuantileError("boolean values are not numeric samples")
    try:
        result = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError, OverflowError) as exc:
        raise QuantileError(f"sample is not a finite number: {value!r}") from exc
    if not math.isfinite(result):
        raise QuantileError("quantile samples must be finite")
    return result


def normalize_probability(probability: float) -> float:
    if isinstance(probability, bool) or not isinstance(probability, (int, float)):
        raise QuantileError("quantile probability must be a number in [0, 1]")
    probability = float(probability)
    if not math.isfinite(probability) or not 0.0 <= probability <= 1.0:
        raise QuantileError("quantile probability must be in [0, 1]")
    return probability


def relative_error(estimate: float, reference: float) -> float:
    """Return scale-aware relative error.

    For a nonzero reference this is ``abs(estimate-reference)/abs(reference)``.
    When the reference is exactly zero, absolute error is returned because a
    relative denominator is undefined.  The validation harness separately
    reports absolute error for near-zero quantiles.
    """
    denominator = abs(reference)
    if denominator == 0.0:
        return abs(estimate - reference)
    return abs(estimate - reference) / denominator


@dataclass(frozen=True, slots=True)
class QuantileReport:
    probabilities: tuple[float, ...]
    values: tuple[float, ...]
    window_size: int
    observed: int

    def as_dict(self) -> dict[str, object]:
        return {
            "probabilities": list(self.probabilities),
            "values": list(self.values),
            "window_size": self.window_size,
            "observed": self.observed,
        }


class SlidingWindowQuantile:
    """Exact quantiles for a fixed-capacity sliding window.

    Parameters
    ----------
    window_size:
        Maximum number of samples retained in the current window.  The ring
        buffer and sorted multiset are allocated once and reused.
    percentiles:
        Default probabilities returned by :meth:`quantiles`.
    interpolation:
        ``"linear"`` (NumPy/R-7 style position interpolation) or ``"nearest"``
        (nearest ascending rank).
    """

    def __init__(
        self,
        window_size: int = 4096,
        percentiles: Sequence[float] = DEFAULT_PERCENTILES,
        interpolation: str = "linear",
    ) -> None:
        if isinstance(window_size, bool) or not isinstance(window_size, int):
            raise QuantileError("window_size must be a positive integer")
        if window_size <= 0:
            raise QuantileError("window_size must be positive")
        if interpolation not in ("linear", "nearest"):
            raise QuantileError('interpolation must be "linear" or "nearest"')

        probabilities = tuple(normalize_probability(p) for p in percentiles)
        if any(probabilities[i] > probabilities[i + 1] for i in range(len(probabilities) - 1)):
            raise QuantileError("percentiles must be nondecreasing")

        self._capacity = window_size
        self._percentiles = probabilities
        self._interpolation = interpolation
        self._ring: list[float | None] = [None] * window_size
        self._ordered: list[float] = []
        self._write_index = 0
        self._size = 0
        self._observed = 0

    @property
    def window_size(self) -> int:
        return self._capacity

    @property
    def size(self) -> int:
        return self._size

    @property
    def observed(self) -> int:
        return self._observed

    @property
    def percentiles(self) -> tuple[float, ...]:
        return self._percentiles

    @property
    def values(self) -> tuple[float, ...]:
        return tuple(self._ordered)

    def memory_bytes(self) -> int:
        """Estimate deterministic resident state owned by the summary.

        The ring references and sorted list reference the same float objects.
        Python's list allocation sizes are included; float payloads are
        counted once.
        """
        ring_bytes = self._ring.__sizeof__()
        ordered_bytes = self._ordered.__sizeof__()
        sample_bytes = self._size * sys_float_size()
        return ring_bytes + ordered_bytes + sample_bytes

    def add(self, value: object) -> None:
        """Insert one sample and evict the oldest sample when full."""
        sample = as_finite_float(value)

        if self._size == self._capacity:
            oldest = self._ring[self._write_index]
            if oldest is None:  # pragma: no cover - invariant guard
                raise QuantileError("ring invariant violated")
            remove_index = bisect.bisect_left(self._ordered, oldest)
            if remove_index >= len(self._ordered) or self._ordered[remove_index] != oldest:
                raise QuantileError("sorted window does not contain evicted sample")
            self._ordered.pop(remove_index)
        else:
            self._size += 1

        self._ring[self._write_index] = sample
        bisect.insort(self._ordered, sample)
        self._write_index = (self._write_index + 1) % self._capacity
        self._observed += 1

    def extend(self, values: Iterable[object]) -> None:
        for value in values:
            self.add(value)

    def quantile(self, probability: float) -> float:
        """Return one quantile of the current window."""
        probability = normalize_probability(probability)
        if self._size == 0:
            raise QuantileError("cannot query quantile of an empty window")

        ordered = self._ordered
        count = self._size
        if self._interpolation == "nearest":
            rank_index = math.ceil(probability * count) - 1
            if rank_index < 0:
                rank_index = 0
            elif rank_index >= count:
                rank_index = count - 1
            return ordered[rank_index]

        position = probability * (count - 1)
        lower = math.floor(position)
        if lower >= count - 1:
            return ordered[-1]
        fraction = position - lower
        if fraction == 0.0:
            return ordered[lower]
        low = ordered[lower]
        high = ordered[lower + 1]
        return low + (high - low) * fraction

    def quantiles(self, probabilities: Sequence[float] | None = None) -> tuple[float, ...]:
        selected = self._percentiles if probabilities is None else tuple(probabilities)
        return tuple(self.quantile(p) for p in selected)

    def report(self, probabilities: Sequence[float] | None = None) -> QuantileReport:
        selected = self._percentiles if probabilities is None else tuple(self._percentiles)
        return QuantileReport(selected, self.quantiles(selected), self._capacity, self._observed)

    def clear(self) -> None:
        """Remove all samples while retaining allocated fixed-capacity storage."""
        self._ring = [None] * self._capacity
        self._ordered.clear()
        self._write_index = 0
        self._size = 0
        self._observed = 0


def sys_float_size() -> int:
    return float(0.0).__sizeof__()
