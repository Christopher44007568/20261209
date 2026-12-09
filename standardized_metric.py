"""Scale-invariant standardization with bounded state.

The public API has two entry points:

``standardize(values)``
    Standardize a finite batch of values.

``StandardizedMetric(window_size).update(value)``
    Add one value to a fixed-size sliding window and return the standardized
    score for that value.
"""

from __future__ import annotations

import math
from typing import Iterable, List, NamedTuple, Sequence

__all__ = ["StandardizedMetric", "standardize", "standardize_last"]

_DEFAULT_WINDOW_SIZE = 128


class _Stats(NamedTuple):
    """Moments normalized by the aggregate's largest absolute value."""

    count: int
    scale: float
    mean: float
    m2: float


_EMPTY = _Stats(0, 0.0, 0.0, 0.0)


def _as_finite_float(value: float) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("metric values must be numeric") from exc
    if not math.isfinite(number):
        raise ValueError("metric values must be finite")
    return number


def _single_stats(value: float) -> _Stats:
    scale = abs(value)
    if scale == 0.0:
        return _Stats(1, 0.0, 0.0, 0.0)
    return _Stats(1, scale, value / scale, 0.0)


def _combine(left: _Stats, right: _Stats) -> _Stats:
    """Combine two moment aggregates with Chan's parallel algorithm."""
    if left.count == 0:
        return right
    if right.count == 0:
        return left

    scale = max(left.scale, right.scale)
    if scale == 0.0:
        return _Stats(left.count + right.count, 0.0, 0.0, 0.0)

    left_weight = left.scale / scale
    right_weight = right.scale / scale
    left_mean = left.mean * left_weight
    right_mean = right.mean * right_weight
    left_m2 = left.m2 * left_weight * left_weight
    right_m2 = right.m2 * right_weight * right_weight

    count = left.count + right.count
    delta = right_mean - left_mean
    mean = left_mean + delta * right.count / count
    correction = delta * delta * left.count * right.count / count
    return _Stats(count, scale, mean, left_m2 + right_m2 + correction)


def _score_from_stats(value: float, stats: _Stats) -> float:
    if stats.count <= 1 or stats.scale == 0.0 or stats.m2 <= 0.0:
        return 0.0
    variance = stats.m2 / stats.count
    if variance <= 0.0 or not math.isfinite(variance):
        return 0.0
    divisor = math.sqrt(variance)
    if divisor == 0.0 or not math.isfinite(divisor):
        return 0.0
    score = (value / stats.scale - stats.mean) / divisor
    if not math.isfinite(score):
        return 0.0
    return score


def _normalized_scores(values: Sequence[float]) -> List[float]:
    """Return z-scores calculated entirely on values scaled into [-1, 1]."""
    count = len(values)
    if count <= 1:
        return [0.0] * count

    scale = max(abs(value) for value in values)
    if scale == 0.0:
        return [0.0] * count

    normalized = [value / scale for value in values]
    mean = math.fsum(normalized) / count
    centered = [value - mean for value in normalized]
    variance = math.fsum(value * value for value in centered) / count

    # A constant window has no meaningful z-score. Zero is finite, stable, and
    # keeps every item tied rather than producing NaN or infinities.
    if variance <= 0.0:
        return [0.0] * count

    divisor = math.sqrt(variance)
    if divisor == 0.0 or not math.isfinite(divisor):
        return [0.0] * count
    return [value / divisor for value in centered]


def standardize(values: Iterable[float]) -> List[float]:
    """Standardize all values as one batch.

    Positive global scaling leaves each returned score unchanged. The
    computation first divides every value by the largest absolute value, so
    tiny and large magnitudes cannot overflow or underflow intermediate sums.
    A zero-variance batch returns a list of zeros.
    """
    normalized = [_as_finite_float(value) for value in values]
    return _normalized_scores(normalized)


def standardize_last(values: Iterable[float]) -> float:
    """Standardize only the last value in a finite batch."""
    normalized = [_as_finite_float(value) for value in values]
    if not normalized:
        raise ValueError("at least one value is required")
    return _normalized_scores(normalized)[-1]


class StandardizedMetric:
    """Fixed-window standardized metric with O(log N) worst-case updates.

    A fixed-capacity segment tree stores numerically stable moment aggregates.
    Updating a leaf and recomputing its ancestors avoids subtracting expired
    observations from running sums, which would cause cancellation when a
    window contains tiny variations or becomes constant.
    """

    __slots__ = ("_count", "_next", "_size", "_tree", "_values", "_window_size")

    def __init__(self, window_size: int = _DEFAULT_WINDOW_SIZE) -> None:
        if isinstance(window_size, bool) or not isinstance(window_size, int):
            raise TypeError("window_size must be an integer")
        if window_size <= 0:
            raise ValueError("window_size must be positive")
        self._window_size = window_size
        self._size = 1 << (window_size - 1).bit_length()
        self._tree: List[_Stats] = [_EMPTY] * (2 * self._size)
        self._values = [0.0] * window_size
        self._count = 0
        self._next = 0

    @property
    def window_size(self) -> int:
        """Maximum number of observations retained."""
        return self._window_size

    def __len__(self) -> int:
        return self._count

    def clear(self) -> None:
        """Discard retained observations without changing the window size."""
        self._tree = [_EMPTY] * (2 * self._size)
        self._values = [0.0] * self._window_size
        self._count = 0
        self._next = 0

    def update(self, value: float) -> float:
        """Append a value and return its score in the current fixed window."""
        number = _as_finite_float(value)
        slot = self._next
        self._values[slot] = number

        node = self._size + slot
        self._tree[node] = _single_stats(number)
        node //= 2
        while node:
            self._tree[node] = _combine(
                self._tree[node * 2], self._tree[node * 2 + 1]
            )
            node //= 2

        self._next = (slot + 1) % self._window_size
        if self._count < self._window_size:
            self._count += 1
        return _score_from_stats(number, self._tree[1])

    push = update

    def values(self) -> List[float]:
        """Return a snapshot of the retained window.

        The copy is bounded by ``window_size``; the component itself never
        retains observations older than that.
        """
        if self._count < self._window_size:
            return self._values[: self._count]
        return self._values[self._next :] + self._values[: self._next]
