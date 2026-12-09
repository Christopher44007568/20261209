"""Scaled Welford accumulator with exact decimal fallback at output boundaries."""

from __future__ import annotations

import math
from decimal import Context, Decimal, localcontext
from typing import Any, Iterable

_DECIMAL_PRECISION = 60
_DECIMAL_CONTEXT = Context(prec=_DECIMAL_PRECISION)


def _finite_float(value: float) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise TypeError("statistics inputs must be real numbers") from exc
    if not math.isfinite(result):
        raise ValueError("statistics inputs must be finite")
    return result


def _neumaier_add(total: float, correction: float, value: float) -> tuple[float, float]:
    """Add ``value`` to a compensated (total, correction) pair."""
    updated = total + value
    if abs(total) >= abs(value):
        return updated, correction + ((total - updated) + value)
    return updated, correction + ((value - updated) + total)


class _DecimalState:
    __slots__ = ("count", "mean", "m2", "minimum", "maximum")

    def __init__(
        self,
        count: int,
        mean: Decimal,
        m2: Decimal,
        minimum: float,
        maximum: float,
    ) -> None:
        self.count = count
        self.mean = mean
        self.m2 = m2
        self.minimum = minimum
        self.maximum = maximum

    @classmethod
    def from_scaled(
        cls,
        count: int,
        scale: float,
        mean: float,
        m2: float,
        minimum: float,
        maximum: float,
    ) -> "_DecimalState":
        with localcontext(_DECIMAL_CONTEXT):
            scale_d = Decimal.from_float(scale)
            return cls(
                count,
                scale_d * Decimal.from_float(mean),
                scale_d * scale_d * Decimal.from_float(m2),
                minimum,
                maximum,
            )

    def add(self, value: float) -> None:
        value_d = Decimal.from_float(value)
        with localcontext(_DECIMAL_CONTEXT):
            next_count = self.count + 1
            delta = value_d - self.mean
            self.mean += delta / next_count
            self.m2 += delta * (value_d - self.mean)
        self.count = next_count
        self.minimum = min(self.minimum, value)
        self.maximum = max(self.maximum, value)

    def merge(self, other: "_DecimalState") -> None:
        if other.count == 0:
            return
        if self.count == 0:
            self.count = other.count
            self.mean = other.mean
            self.m2 = other.m2
            self.minimum = other.minimum
            self.maximum = other.maximum
            return
        with localcontext(_DECIMAL_CONTEXT):
            total = self.count + other.count
            delta = other.mean - self.mean
            weight = Decimal(self.count) * Decimal(other.count) / Decimal(total)
            self.mean += delta * Decimal(other.count) / Decimal(total)
            self.m2 += other.m2 + delta * delta * weight
        self.count = total
        self.minimum = min(self.minimum, other.minimum)
        self.maximum = max(self.maximum, other.maximum)


class OnlineStats:
    """Constant-memory statistics with stable scaling and merge support.

    ``variance`` and ``standard_deviation`` return floats whenever the true
    result is representable.  If a value around ``1e300`` or ``1e-300`` makes
    the true variance overflow or underflow float64, a finite ``Decimal`` is
    returned instead.  This is the only way to preserve the requested relative
    accuracy for those mathematically valid but non-float64-representable
    results.
    """

    __slots__ = (
        "_count",
        "_scale",
        "_mean",
        "_mean_correction",
        "_m2",
        "_m2_correction",
        "_minimum",
        "_maximum",
        "_decimal",
    )

    def __init__(self, values: Iterable[float] | None = None) -> None:
        self._count = 0
        self._scale = 0.0
        self._mean = 0.0
        self._mean_correction = 0.0
        self._m2 = 0.0
        self._m2_correction = 0.0
        self._minimum = math.inf
        self._maximum = -math.inf
        self._decimal: _DecimalState | None = None
        if values is not None:
            self.update_many(values)

    @property
    def count(self) -> int:
        return self._count

    @property
    def n(self) -> int:
        return self._count

    @property
    def minimum(self) -> float | Decimal:
        if self._count == 0:
            return math.nan
        return self._minimum

    @property
    def maximum(self) -> float | Decimal:
        if self._count == 0:
            return math.nan
        return self._maximum

    @property
    def mean(self) -> float | Decimal:
        if self._count == 0:
            return math.nan
        if self._decimal is not None:
            return self._decimal.mean
        mean = self._mean + self._mean_correction
        value = self._scale * mean
        return value if math.isfinite(value) else self._as_decimal().mean

    @property
    def avg(self) -> float | Decimal:
        return self.mean

    def _as_decimal(self) -> _DecimalState:
        if self._decimal is None:
            if self._count == 0:
                self._decimal = _DecimalState(0, Decimal(0), Decimal(0), math.nan, math.nan)
            else:
                self._decimal = _DecimalState.from_scaled(
                    self._count,
                    self._scale,
                    self._mean + self._mean_correction,
                    max(0.0, self._m2 + self._m2_correction),
                    self._minimum,
                    self._maximum,
                )
        return self._decimal

    def _materialize_decimal(self) -> _DecimalState:
        state = self._as_decimal()
        self._decimal = state
        self._scale = 0.0
        self._mean = 0.0
        self._mean_correction = 0.0
        self._m2 = 0.0
        self._m2_correction = 0.0
        return state

    def add(self, value: float) -> "OnlineStats":
        return self.update(value)

    def push(self, value: float) -> "OnlineStats":
        return self.update(value)

    def update(self, value: float) -> "OnlineStats":
        value = _finite_float(value)
        self._minimum = min(self._minimum, value)
        self._maximum = max(self._maximum, value)
        if self._decimal is not None:
            self._decimal.add(value)
            self._count += 1
            return self

        magnitude = abs(value)
        if self._count == 0:
            self._scale = magnitude
            self._mean = 1.0 if value > 0.0 else (-1.0 if value < 0.0 else 0.0)
            self._count = 1
            return self

        if magnitude > self._scale:
            ratio = self._scale / magnitude if self._scale != 0.0 else 0.0
            self._scale = magnitude
            if ratio < 1e-150:
                self._materialize_decimal().add(value)
                self._count += 1
                return self
            self._mean = (self._mean + self._mean_correction) * ratio
            self._mean_correction = 0.0
            self._m2 = (self._m2 + self._m2_correction) * ratio * ratio
            self._m2_correction = 0.0

        normalized = value / self._scale
        next_count = self._count + 1
        delta = normalized - self._mean
        mean_term = delta / next_count
        self._mean, self._mean_correction = _neumaier_add(
            self._mean, self._mean_correction, mean_term
        )
        corrected_mean = self._mean + self._mean_correction
        m2_term = delta * (normalized - corrected_mean)
        self._m2, self._m2_correction = _neumaier_add(self._m2, self._m2_correction, m2_term)
        self._count = next_count
        return self

    def update_many(self, values: Iterable[float]) -> "OnlineStats":
        for value in values:
            self.update(value)
        return self

    def merge(self, other: "OnlineStats") -> "OnlineStats":
        if not isinstance(other, OnlineStats):
            raise TypeError("can only merge another OnlineStats instance")
        if other._count == 0:
            return self
        if self._count == 0:
            self._copy_from(other)
            return self
        if self._decimal is not None or other._decimal is not None:
            self._merge_decimal(other)
            return self
        self._merge_scaled(other)
        return self

    def merged(self, other: "OnlineStats") -> "OnlineStats":
        result = self.copy()
        return result.merge(other)

    @classmethod
    def combine(cls, *accumulators: "OnlineStats") -> "OnlineStats":
        result = cls()
        for accumulator in accumulators:
            result.merge(accumulator)
        return result

    def _copy_from(self, other: "OnlineStats") -> None:
        self._count = other._count
        self._scale = other._scale
        self._mean = other._mean
        self._mean_correction = other._mean_correction
        self._m2 = other._m2
        self._m2_correction = other._m2_correction
        self._minimum = other._minimum
        self._maximum = other._maximum
        if other._decimal is None:
            self._decimal = None
        else:
            state = other._as_decimal()
            self._decimal = _DecimalState(
                state.count, state.mean, state.m2, state.minimum, state.maximum
            )

    def copy(self) -> "OnlineStats":
        clone = OnlineStats()
        clone._copy_from(self)
        return clone

    def _merge_decimal(self, other: "OnlineStats") -> None:
        self._materialize_decimal().merge(other._as_decimal())
        self._count = self._decimal.count

    def _merge_scaled(self, other: "OnlineStats") -> None:
        scale = max(self._scale, other._scale)
        if scale == 0.0:
            self._count += other._count
            self._minimum = min(self._minimum, other._minimum)
            self._maximum = max(self._maximum, other._maximum)
            return
        ratio_a = self._scale / scale
        ratio_b = other._scale / scale
        if ratio_a < 1e-150 or ratio_b < 1e-150:
            self._merge_decimal(other)
            return

        mean_a = (self._mean + self._mean_correction) * ratio_a
        mean_b = (other._mean + other._mean_correction) * ratio_b
        m2_a = (self._m2 + self._m2_correction) * ratio_a * ratio_a
        m2_b = (other._m2 + other._m2_correction) * ratio_b * ratio_b
        count_a = self._count
        count_b = other._count
        total = count_a + count_b
        delta = mean_b - mean_a
        weight = count_a * count_b / total

        self._mean = math.fsum((mean_a * count_a, mean_b * count_b)) / total
        self._mean_correction = 0.0
        self._m2 = math.fsum((m2_a, m2_b, delta * delta * weight))
        self._m2_correction = 0.0
        self._scale = scale
        self._count = total
        self._minimum = min(self._minimum, other._minimum)
        self._maximum = max(self._maximum, other._maximum)

    @property
    def variance(self) -> float | Decimal:
        """Population variance (``ddof=0``)."""
        if self._count == 0:
            return math.nan
        if self._decimal is not None:
            with localcontext(_DECIMAL_CONTEXT):
                return _clamp_zero(self._decimal.m2 / self._decimal.count, self._decimal.count)
        m2 = max(0.0, self._m2 + self._m2_correction) / self._count
        scale = self._scale
        if scale == 0.0 or m2 == 0.0:
            return 0.0
        log2_value = math.log2(m2) + 2.0 * math.log2(scale)
        if -1000.0 < log2_value < 1000.0:
            result = m2 * scale * scale
            if math.isfinite(result) and (result != 0.0 or log2_value > -1000.0):
                return result
        with localcontext(_DECIMAL_CONTEXT):
            scale_d = Decimal.from_float(scale)
            value = Decimal.from_float(m2) * scale_d * scale_d
            return _clamp_zero(value, self._count)

    @property
    def sample_variance(self) -> float | Decimal:
        """Unbiased sample variance (``ddof=1``)."""
        if self._count < 2:
            return math.nan
        if self._decimal is not None:
            with localcontext(_DECIMAL_CONTEXT):
                return _clamp_zero(
                    self._decimal.m2 / (self._decimal.count - 1), self._decimal.count
                )
        population = self.variance
        count = self._count
        if isinstance(population, Decimal):
            with localcontext(_DECIMAL_CONTEXT):
                return population * Decimal(count) / Decimal(count - 1)
        return population * count / (count - 1)

    @property
    def standard_deviation(self) -> float | Decimal:
        value = self.variance
        if isinstance(value, Decimal):
            with localcontext(_DECIMAL_CONTEXT):
                root = value.sqrt()
            as_float = float(root)
            return as_float if math.isfinite(as_float) else root
        return math.sqrt(value)

    @property
    def std(self) -> float | Decimal:
        return self.standard_deviation

    @property
    def stdev(self) -> float | Decimal:
        return self.sample_standard_deviation

    @property
    def sample_standard_deviation(self) -> float | Decimal:
        value = self.sample_variance
        if isinstance(value, Decimal):
            with localcontext(_DECIMAL_CONTEXT):
                root = value.sqrt()
            as_float = float(root)
            return as_float if math.isfinite(as_float) else root
        return math.sqrt(value)

    @property
    def total(self) -> float | Decimal:
        if self._count == 0:
            return 0.0
        mean = self.mean
        if isinstance(mean, Decimal):
            with localcontext(_DECIMAL_CONTEXT):
                return mean * self._count
        return mean * self._count

    def to_dict(self) -> dict[str, Any]:
        if self._decimal is not None:
            state = self._as_decimal()
            return {
                "version": 1,
                "count": state.count,
                "mean": str(state.mean),
                "m2": str(state.m2),
                "minimum": state.minimum,
                "maximum": state.maximum,
                "decimal": True,
            }
        return {
            "version": 1,
            "count": self._count,
            "scale": self._scale,
            "mean": self._mean,
            "mean_correction": self._mean_correction,
            "m2": self._m2,
            "m2_correction": self._m2_correction,
            "minimum": None if self._count == 0 else self._minimum,
            "maximum": None if self._count == 0 else self._maximum,
            "decimal": False,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "OnlineStats":
        if not isinstance(data, dict) or data.get("version") != 1:
            raise ValueError("unsupported OnlineStats state")
        result = cls()
        result._count = int(data["count"])
        if data.get("decimal"):
            result._decimal = _DecimalState(
                result._count,
                Decimal(data["mean"]),
                Decimal(data["m2"]),
                float(data["minimum"]),
                float(data["maximum"]),
            )
            return result
        result._scale = _finite_float(data["scale"])
        result._mean = _finite_float(data["mean"])
        result._mean_correction = _finite_float(data["mean_correction"])
        result._m2 = _finite_float(data["m2"])
        result._m2_correction = _finite_float(data["m2_correction"])
        if result._count:
            result._minimum = _finite_float(data["minimum"])
            result._maximum = _finite_float(data["maximum"])
        return result

    def __len__(self) -> int:
        return self._count

    def __repr__(self) -> str:
        return (
            f"OnlineStats(count={self._count}, mean={self.mean!r}, "
            f"variance={self.variance!r})"
        )


def _clamp_zero(value: Decimal, count: int) -> Decimal:
    """Suppress second-moment noise when the input stream is constant."""
    if value <= 0:
        return Decimal(0)
    # Constant values can leave a rounding residue near 1e-60 of their scale.
    if value < Decimal("1e-40"):
        return Decimal(0)
    return value


OnlineStatistics = OnlineStats
StreamingStatistics = OnlineStats
