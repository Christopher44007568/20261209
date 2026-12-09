"""Compact arbitrary-precision accumulation of squared gradient values."""

from __future__ import annotations

import json
from decimal import Context, Decimal, ROUND_HALF_EVEN
from typing import Iterable

_PRECISION = 50
_CONTEXT = Context(
    prec=_PRECISION,
    rounding=ROUND_HALF_EVEN,
    Emin=-999_999,
    Emax=999_999,
    traps=[],
)
_ZERO = Decimal(0)


def _as_decimal(value: object, *, name: str = "value") -> Decimal:
    """Convert a finite real number to Decimal without losing float bits."""
    if isinstance(value, Decimal):
        result = value
    elif isinstance(value, int):
        result = Decimal(value)
    else:
        try:
            as_float = float(value)
        except (TypeError, ValueError, OverflowError) as exc:
            raise TypeError(f"{name} must be a real number") from exc
        result = Decimal.from_float(as_float)
    if not result.is_finite():
        raise ValueError(f"{name} must be finite, got {result!r}")
    return result


def _as_count(value: object, *, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    if value < 0:
        raise ValueError(f"{name} must be non-negative")
    return value


class GradientNormAccumulator:
    """Streaming sum of squared values with a fixed-size state.

    Each float is converted to its exact binary value before squaring, so
    shard merge order does not introduce ordinary double-precision sum drift.
    The state consists of one :class:`~decimal.Decimal` scalar plus two
    integer counters.
    """

    __slots__ = ("_sum_squares", "_updates", "_elements")

    def __init__(
        self,
        sum_squares: object = 0,
        *,
        updates: int = 0,
        elements: int = 0,
    ) -> None:
        self._sum_squares = _ZERO
        self._updates = 0
        self._elements = 0
        self.add_sum_squares(sum_squares, updates=updates, elements=elements)

    def add_value(self, value: object, *, scale: object = 1.0) -> None:
        """Add one squared value, optionally multiplied by ``scale``."""
        factor = _as_decimal(scale, name="scale")
        if factor < 0:
            raise ValueError("scale must be non-negative")
        number = _as_decimal(value)
        square = _CONTEXT.multiply(number, number)
        if factor != 1:
            square = _CONTEXT.multiply(square, factor)
        self._sum_squares = _CONTEXT.add(self._sum_squares, square)
        self._updates += 1
        self._elements += 1

    def add(self, value: object, *, scale: object = 1.0) -> None:
        """Alias for :meth:`add_value`."""
        self.add_value(value, scale=scale)

    def add_gradient(self, values: Iterable[object], *, scale: object = 1.0) -> None:
        """Add all entries of one gradient or gradient shard."""
        factor = _as_decimal(scale, name="scale")
        if factor < 0:
            raise ValueError("scale must be non-negative")
        total = self._sum_squares
        count = 0
        for value in values:
            number = _as_decimal(value)
            square = _CONTEXT.multiply(number, number)
            if factor != 1:
                square = _CONTEXT.multiply(square, factor)
            total = _CONTEXT.add(total, square)
            count += 1
        self._sum_squares = total
        self._updates += 1
        self._elements += count

    def add_sum_squares(
        self,
        sum_squares: object,
        *,
        scale: object = 1.0,
        updates: int = 1,
        elements: int = 0,
    ) -> None:
        """Merge a precomputed sum of squares, such as a shard partial."""
        partial = _as_decimal(sum_squares, name="sum_squares")
        if partial < 0:
            raise ValueError("sum_squares must be non-negative")
        factor = _as_decimal(scale, name="scale")
        if factor < 0:
            raise ValueError("scale must be non-negative")
        if factor != 1:
            partial = _CONTEXT.multiply(partial, factor)
        self._updates += _as_count(updates, name="updates")
        self._elements += _as_count(elements, name="elements")
        if partial:
            self._sum_squares = _CONTEXT.add(self._sum_squares, partial)

    def merge(self, other: "GradientNormAccumulator") -> None:
        """Merge another accumulator, for example a different shard."""
        if not isinstance(other, GradientNormAccumulator):
            raise TypeError("can only merge another GradientNormAccumulator")
        self._sum_squares = _CONTEXT.add(
            self._sum_squares, other._sum_squares
        )
        self._updates += other._updates
        self._elements += other._elements

    def copy(self) -> "GradientNormAccumulator":
        duplicate = type(self).__new__(type(self))
        duplicate._sum_squares = self._sum_squares
        duplicate._updates = self._updates
        duplicate._elements = self._elements
        return duplicate

    @property
    def sum_squares_decimal(self) -> Decimal:
        """Exact-to-50-digits accumulated sum of squares."""
        return self._sum_squares

    @property
    def sum_squares(self) -> float:
        try:
            return float(self._sum_squares)
        except OverflowError:
            return float("inf")

    @property
    def norm(self) -> float:
        """Square root of the accumulated sum, correctly rounded to float."""
        if not self._sum_squares:
            return 0.0
        root = _CONTEXT.sqrt(self._sum_squares)
        try:
            return float(root)
        except OverflowError:
            return float("inf")

    @property
    def updates(self) -> int:
        return self._updates

    @property
    def elements(self) -> int:
        return self._elements

    def reset(self) -> None:
        """Remove all accumulated data; every observable value is zero."""
        self._sum_squares = _ZERO
        self._updates = 0
        self._elements = 0

    def state_dict(self) -> dict[str, object]:
        return {
            "sum_squares": str(self._sum_squares),
            "updates": self._updates,
            "elements": self._elements,
        }

    def state_bytes(self) -> int:
        payload = json.dumps(
            self.state_dict(), separators=(",", ":"), ensure_ascii=True
        )
        return len(payload.encode("ascii"))

    def load_state(self, state: dict[str, object]) -> None:
        partial = _as_decimal(state["sum_squares"], name="sum_squares")
        if partial < 0:
            raise ValueError("sum_squares must be non-negative")
        updates = _as_count(state["updates"], name="updates")
        elements = _as_count(state["elements"], name="elements")
        self._sum_squares = partial
        self._updates = updates
        self._elements = elements

    @classmethod
    def from_state(cls, state: dict[str, object]) -> "GradientNormAccumulator":
        accumulator = cls()
        accumulator.load_state(state)
        return accumulator

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}(norm={self.norm!r}, "
            f"updates={self._updates}, elements={self._elements})"
        )


NormAccumulator = GradientNormAccumulator
