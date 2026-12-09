"""Numerically stable, mergeable weighted statistics.

The accumulator keeps three compensated quantities:

* ``total_weight`` is a Kahan compensated sum, so weights many orders of
  magnitude smaller than the running total are not silently dropped.
* ``mean`` and ``m2`` follow the weighted Welford recurrence online and the
  parallel (Chan) merge formula across chunks, keeping variance stable even
  when a single weight dwarfs every other weight.
* ``min`` / ``max`` track the extreme observed values directly.

Zero-weight observations are accepted and counted separately but never move
the statistics.  Duplicate ``update_id`` / ``chunk_id`` values are recorded
once, which makes retries idempotent.
"""
from __future__ import annotations

import math

from typing import Any, Iterable, Mapping

__all__ = [
    "WeightedStats",
    "WeightedSummary",
    "WeightedStatsError",
    "relative_error",
]


class WeightedStatsError(ValueError):
    """Raised when a weight or sample value cannot be accumulated."""


def relative_error(actual: float, expected: float) -> float:
    """Relative error against a non-zero reference value."""
    if expected == 0.0:
        return abs(actual - expected)
    return abs(actual - expected) / abs(expected)


def _as_weight(weight: object) -> float:
    value = float(weight)  # type: ignore[arg-type]
    if not math.isfinite(value) or value < 0.0:
        raise WeightedStatsError(
            f"weight must be a finite, non-negative number, got {weight!r}"
        )
    return value


def _as_value(value: object) -> float:
    number = float(value)  # type: ignore[arg-type]
    if not math.isfinite(number):
        raise WeightedStatsError(f"sample value must be finite, got {value!r}")
    return number


class _Accumulator:
    """Shared weighted-Welford state for streams and summaries."""

    __slots__ = (
        "_weight",
        "_weight_carry",
        "_mean",
        "_m2",
        "_minimum",
        "_maximum",
        "observation_count",
        "zero_weight_count",
    )

    def __init__(self) -> None:
        self._weight = 0.0
        self._weight_carry = 0.0
        self._mean = 0.0
        self._m2 = 0.0
        self._minimum = math.inf
        self._maximum = -math.inf
        self.observation_count = 0
        self.zero_weight_count = 0

    def _add_weight(self, weight: float) -> float:
        adjusted = weight - self._weight_carry
        total = self._weight + adjusted
        self._weight_carry = (total - self._weight) - adjusted
        self._weight = total
        return total

    def _observe(self, value: float, weight: float, total: float) -> None:
        delta = value - self._mean
        adjustment = weight / total
        self._mean += adjustment * delta
        self._m2 += weight * delta * (value - self._mean)
        if value < self._minimum:
            self._minimum = value
        if value > self._maximum:
            self._maximum = value

    def _combine(self, other: "_Accumulator") -> None:
        if other._weight == 0.0:
            self.observation_count += other.observation_count
            self.zero_weight_count += other.zero_weight_count
            return
        previous_weight = self._weight
        if previous_weight == 0.0:
            self._weight = other._weight
            self._weight_carry = other._weight_carry
            self._mean = other._mean
            self._m2 = other._m2
            self._minimum = other._minimum
            self._maximum = other._maximum
        else:
            total = self._add_weight(other._weight)
            delta = other._mean - self._mean
            shared = previous_weight * other._weight / total
            self._mean += (other._weight / total) * delta
            self._m2 += other._m2 + delta * delta * shared
            if other._minimum < self._minimum:
                self._minimum = other._minimum
            if other._maximum > self._maximum:
                self._maximum = other._maximum
        self.observation_count += other.observation_count
        self.zero_weight_count += other.zero_weight_count

    @property
    def total_weight(self) -> float:
        return self._weight

    @property
    def mean(self) -> float | None:
        if self._weight == 0.0:
            return None
        return self._mean

    @property
    def variance(self) -> float | None:
        """Population weighted variance (``m2 / total_weight``)."""
        if self._weight == 0.0:
            return None
        return self._m2 / self._weight

    @property
    def minimum(self) -> float | None:
        return None if self._minimum == math.inf else self._minimum

    @property
    def maximum(self) -> float | None:
        return None if self._maximum == -math.inf else self._maximum


class WeightedStats(_Accumulator):
    """Streaming weighted accumulator with idempotent updates.

    Each ``update`` accepts one weighted sample.  When ``update_id`` is given,
    repeating the same identifier is ignored, so replaying a failed batch does
    not change any statistic a second time.
    """

    __slots__ = ("_update_ids",)

    def __init__(self) -> None:
        super().__init__()
        self._update_ids: set[object] = set()

    def update(
        self, value: object, weight: object = 1.0, update_id: object | None = None
    ) -> bool:
        """Add one weighted sample; return ``True`` if it was applied."""
        if update_id is not None:
            if update_id in self._update_ids:
                return False
            self._update_ids.add(update_id)

        sample = _as_value(value)
        weighted = _as_weight(weight)
        self.observation_count += 1
        if weighted == 0.0:
            self.zero_weight_count += 1
            return True

        total = self._add_weight(weighted)
        self._observe(sample, weighted, total)
        return True

    def update_many(
        self,
        records: Iterable[Any],
    ) -> int:
        """Apply a stream of records.

        A record may be a ``(value, weight)`` pair, a
        ``(value, weight, update_id)`` triple, or a mapping with those keys.
        Returns the number of records actually applied.
        """
        applied = 0
        for record in records:
            if isinstance(record, Mapping):
                if self.update(
                    record["value"],
                    record.get("weight", 1.0),
                    record.get("update_id"),
                ):
                    applied += 1
                continue
            record = tuple(record)
            if len(record) == 2:
                sample, weighted = record
                identifier = None
            elif len(record) == 3:
                sample, weighted, identifier = record
            else:
                raise WeightedStatsError(
                    "each record must be (value, weight) or (value, weight, update_id)"
                )
            if self.update(sample, weighted, identifier):
                applied += 1
        return applied

    def merge_summary(self, summary: "WeightedSummary | Mapping[str, Any]") -> bool:
        """Merge one chunk summary; duplicate ``chunk_id`` values are skipped."""
        chunk = WeightedSummary.coerce(summary)
        if chunk.chunk_id is not None and chunk.chunk_id in self._update_ids:
            return False
        if chunk.chunk_id is not None:
            self._update_ids.add(chunk.chunk_id)
        self._combine(chunk)
        return True

    def merge_many(self, summaries: Iterable[Any]) -> int:
        """Merge several chunk summaries, returning the number actually merged."""
        return sum(1 for item in summaries if self.merge_summary(item))

    def snapshot(self, chunk_id: object | None = None) -> "WeightedSummary":
        """Return an independent, mergeable copy of the current state."""
        return WeightedSummary(
            total_weight=self._weight,
            weight_carry=self._weight_carry,
            mean=self._mean,
            m2=self._m2,
            minimum=self._minimum,
            maximum=self._maximum,
            observation_count=self.observation_count,
            zero_weight_count=self.zero_weight_count,
            chunk_id=chunk_id,
        )

    @property
    def seen_update_ids(self) -> int:
        return len(self._update_ids)


class WeightedSummary(_Accumulator):
    """Immutable, serialisable result for one chunk of a stream.

    Summaries are the mergeable unit: workers summarise their partitions with
    :meth:`from_records`, and a reducer combines them with
    :meth:`merge_summaries`.  A stable ``chunk_id`` makes merging the same
    chunk twice a no-op.
    """

    __slots__ = ("chunk_id", "_chunk_ids")

    def __init__(
        self,
        total_weight: float = 0.0,
        mean: float = 0.0,
        m2: float = 0.0,
        observation_count: int = 0,
        zero_weight_count: int = 0,
        minimum: float | None = None,
        maximum: float | None = None,
        chunk_id: object | None = None,
        weight_carry: float = 0.0,
    ) -> None:
        super().__init__()
        self._weight = float(total_weight)
        self._weight_carry = float(weight_carry)
        self._mean = float(mean)
        self._m2 = float(m2)
        self._minimum = math.inf if minimum is None else float(minimum)
        self._maximum = -math.inf if maximum is None else float(maximum)
        self.observation_count = int(observation_count)
        self.zero_weight_count = int(zero_weight_count)
        self.chunk_id = chunk_id
        self._chunk_ids: set[object] = set()
        if chunk_id is not None:
            self._chunk_ids.add(chunk_id)

    # -- constructors ----------------------------------------------------

    @classmethod
    def from_records(
        cls,
        records: Iterable[Any],
        chunk_id: object | None = None,
    ) -> "WeightedSummary":
        """Build a summary directly from weighted records (one pass)."""
        builder = WeightedStats()
        builder.update_many(records)
        summary = builder.snapshot(chunk_id=chunk_id)
        return cls(
            total_weight=summary._weight,
            weight_carry=summary._weight_carry,
            mean=summary._mean,
            m2=summary._m2,
            minimum=summary.minimum,
            maximum=summary.maximum,
            observation_count=summary.observation_count,
            zero_weight_count=summary.zero_weight_count,
            chunk_id=chunk_id,
        )

    @classmethod
    def coerce(cls, item: "WeightedSummary | Mapping[str, Any]") -> "WeightedSummary":
        """Accept a summary or its ``to_dict`` JSON representation."""
        if isinstance(item, WeightedSummary):
            return item
        if isinstance(item, Mapping):
            return cls(
                total_weight=item.get("total_weight") or 0.0,
                weight_carry=item.get("weight_carry") or 0.0,
                mean=item.get("mean") or 0.0,
                m2=item.get("m2") or 0.0,
                minimum=item.get("minimum"),
                maximum=item.get("maximum"),
                observation_count=item.get("observation_count") or 0,
                zero_weight_count=item.get("zero_weight_count") or 0,
                chunk_id=item.get("chunk_id"),
            )
        raise WeightedStatsError(f"cannot coerce {item!r} into a WeightedSummary")

    @classmethod
    def merge_summaries(cls, summaries: Iterable[Any]) -> "WeightedSummary":
        """Merge chunk summaries, skipping any repeated ``chunk_id``."""
        merged = cls()
        seen: set[object] = set()
        for item in summaries:
            chunk = cls.coerce(item)
            if chunk.chunk_id is not None:
                if chunk.chunk_id in seen:
                    continue
                seen.add(chunk.chunk_id)
            merged._combine(chunk)
            merged._chunk_ids.update(chunk._chunk_ids)
        merged._chunk_ids = seen
        if len(seen) == 1:
            merged.chunk_id = next(iter(seen))
        return merged

    # -- serialisation ---------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_weight": self._weight,
            "weight_carry": self._weight_carry,
            "mean": None if self._weight == 0.0 else self._mean,
            "m2": self._m2,
            "minimum": self.minimum,
            "maximum": self.maximum,
            "observation_count": self.observation_count,
            "zero_weight_count": self.zero_weight_count,
            "chunk_id": self.chunk_id,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "WeightedSummary":
        return cls.coerce(payload)

    # -- introspection ---------------------------------------------------

    @property
    def merged_chunk_ids(self) -> frozenset[object]:
        return frozenset(self._chunk_ids)

    @property
    def stddev(self) -> float | None:
        variance = self.variance
        return None if variance is None else math.sqrt(variance)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, WeightedSummary):
            return NotImplemented
        return self.to_dict() == other.to_dict()

    def __repr__(self) -> str:
        return (
            "WeightedSummary("
            f"total_weight={self._weight!r}, mean={self.mean!r}, "
            f"variance={self.variance!r}, observations={self.observation_count}, "
            f"chunk_id={self.chunk_id!r})"
        )
