"""Tumbling-window gradient norm statistics with bounded state."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Iterable

from gradnorm.accumulator import (
    GradientNormAccumulator,
    _CONTEXT,
    _ZERO,
    _as_count,
    _as_decimal,
)


@dataclass(frozen=True, slots=True)
class WindowResult:
    """Completed norm for one arbitrary-size tumbling window."""

    index: int
    norm: float
    sum_squares: float
    updates: int
    elements: int
    sum_squares_decimal: Decimal = field(repr=False, compare=False)


class StreamingGradientNorm:
    """Accumulate gradient norms into arbitrarily delimited windows.

    ``update`` contributes a gradient chunk (or shard). Call
    :meth:`advance_window` at any desired boundary. The class stores only
    squared-sum scalars, never individual gradients or shard identities, so
    its state size is independent of the number of elements and shards.

    If ``window_size`` is provided, a window advances automatically after that
    many ``update`` calls. For multi-shard input, leave it as ``None`` and
    call :meth:`advance_window` once all shards have contributed.
    """

    __slots__ = ("_window_size", "_current", "_total", "_completed", "_last")

    def __init__(self, window_size: int | None = None) -> None:
        if window_size is not None:
            if isinstance(window_size, bool) or not isinstance(window_size, int):
                raise TypeError("window_size must be an integer or None")
            if window_size <= 0:
                raise ValueError("window_size must be positive")
        self._window_size = window_size
        self._current = GradientNormAccumulator()
        self._total = GradientNormAccumulator()
        self._completed = 0
        self._last: WindowResult | None = None

    def update(
        self,
        gradients: Iterable[object],
        *,
        scale: object = 1.0,
        shard: object | None = None,
    ) -> WindowResult | None:
        """Add one gradient chunk; ``shard`` is accepted as caller metadata."""
        del shard
        self._current.add_gradient(gradients, scale=scale)
        return self._maybe_auto_advance()

    def update_sum_squares(
        self,
        sum_squares: object,
        *,
        scale: object = 1.0,
        updates: int = 1,
        elements: int = 0,
        shard: object | None = None,
    ) -> WindowResult | None:
        """Add a precomputed shard sum of squares without retaining shard state."""
        del shard
        self._current.add_sum_squares(
            sum_squares,
            scale=scale,
            updates=updates,
            elements=elements,
        )
        return self._maybe_auto_advance()

    def merge_shard(self, shard: GradientNormAccumulator) -> WindowResult | None:
        """Merge a shard-local accumulator into the current window."""
        self._current.merge(shard)
        return self._maybe_auto_advance()

    def _maybe_auto_advance(self) -> WindowResult | None:
        if self._window_size is None:
            return None
        if self._current.updates < self._window_size:
            return None
        return self.advance_window()

    def advance_window(self) -> WindowResult:
        """Close the current window in constant time and start a fresh one."""
        current = self._current
        partial = current.sum_squares_decimal
        if partial:
            root = _CONTEXT.sqrt(partial)
        else:
            root = _ZERO
        try:
            norm = float(root)
        except OverflowError:
            norm = float("inf")
        try:
            sum_squares = float(partial)
        except OverflowError:
            sum_squares = float("inf")
        result = WindowResult(
            index=self._completed,
            norm=norm,
            sum_squares=sum_squares,
            updates=current.updates,
            elements=current.elements,
            sum_squares_decimal=partial,
        )
        self._total.add_sum_squares(
            partial,
            updates=current.updates,
            elements=current.elements,
        )
        self._last = result
        self._completed += 1
        self._current = GradientNormAccumulator()
        return result

    advance = advance_window
    close_window = advance_window
    commit_window = advance_window

    @property
    def current_sum_squares_decimal(self) -> Decimal:
        return self._current.sum_squares_decimal

    @property
    def total_sum_squares_decimal(self) -> Decimal:
        return self._total.sum_squares_decimal

    @property
    def current_norm(self) -> float:
        return self._current.norm

    @property
    def norm(self) -> float:
        return self.current_norm

    @property
    def total_norm(self) -> float:
        return self._total.norm

    @property
    def global_norm(self) -> float:
        combined = self._total.copy()
        combined.merge(self._current)
        return combined.norm

    @property
    def last_norm(self) -> float:
        return 0.0 if self._last is None else self._last.norm

    @property
    def last_window(self) -> WindowResult | None:
        return self._last

    @property
    def window_count(self) -> int:
        return self._completed

    @property
    def pending_updates(self) -> int:
        return self._current.updates

    @property
    def pending_elements(self) -> int:
        return self._current.elements

    def reset(self) -> None:
        """Clear the current window, history, totals, and counters."""
        self._current = GradientNormAccumulator()
        self._total = GradientNormAccumulator()
        self._completed = 0
        self._last = None

    def state_dict(self) -> dict[str, object]:
        last = None
        if self._last is not None:
            last = {
                "index": self._last.index,
                "sum_squares": str(self._last.sum_squares_decimal),
                "updates": self._last.updates,
                "elements": self._last.elements,
            }
        return {
            "version": 1,
            "window_size": self._window_size,
            "completed": self._completed,
            "current": self._current.state_dict(),
            "total": self._total.state_dict(),
            "last": last,
        }

    def state_bytes(self) -> int:
        payload = json.dumps(
            self.state_dict(), separators=(",", ":"), ensure_ascii=True
        )
        return len(payload.encode("ascii"))

    def load_state(self, state: dict[str, object]) -> None:
        if state.get("version") != 1:
            raise ValueError("unsupported state version")
        raw_window_size = state.get("window_size")
        if raw_window_size is None:
            window_size = None
        else:
            if isinstance(raw_window_size, bool) or not isinstance(
                raw_window_size, int
            ):
                raise TypeError("window_size must be an integer or None")
            if raw_window_size <= 0:
                raise ValueError("window_size must be positive")
            window_size = raw_window_size
        completed = _as_count(state.get("completed"), name="completed")
        current = GradientNormAccumulator.from_state(state["current"])
        total = GradientNormAccumulator.from_state(state["total"])

        last: WindowResult | None = None
        raw_last = state.get("last")
        if raw_last is not None:
            if not isinstance(raw_last, dict):
                raise TypeError("last must be a mapping or None")
            partial = _as_decimal(raw_last["sum_squares"], name="sum_squares")
            if partial < 0:
                raise ValueError("sum_squares must be non-negative")
            index = _as_count(raw_last["index"], name="index")
            updates = _as_count(raw_last["updates"], name="updates")
            elements = _as_count(raw_last["elements"], name="elements")
            root = _ZERO if not partial else _CONTEXT.sqrt(partial)
            try:
                norm = float(root)
            except OverflowError:
                norm = float("inf")
            try:
                sum_squares = float(partial)
            except OverflowError:
                sum_squares = float("inf")
            last = WindowResult(
                index=index,
                norm=norm,
                sum_squares=sum_squares,
                updates=updates,
                elements=elements,
                sum_squares_decimal=partial,
            )
        self._window_size = window_size
        self._current = current
        self._total = total
        self._completed = completed
        self._last = last

    @classmethod
    def from_state(cls, state: dict[str, object]) -> "StreamingGradientNorm":
        stats = cls()
        stats.load_state(state)
        return stats

    def copy(self) -> "StreamingGradientNorm":
        duplicate = type(self).__new__(type(self))
        duplicate._window_size = self._window_size
        duplicate._current = self._current.copy()
        duplicate._total = self._total.copy()
        duplicate._completed = self._completed
        duplicate._last = self._last
        return duplicate

    def merge(self, other: "StreamingGradientNorm") -> None:
        """Merge a peer shard's statistics for the same window boundaries."""
        if not isinstance(other, StreamingGradientNorm):
            raise TypeError("can only merge another StreamingGradientNorm")
        if self._window_size != other._window_size:
            raise ValueError("window_size must match when merging shards")
        if self._completed != other._completed:
            raise ValueError("completed window count must match")
        self._current.merge(other._current)
        self._total.merge(other._total)
        if self._last is None and other._last is None:
            return
        if self._last is None or other._last is None:
            raise ValueError("completed streams must both have a last window")
        if self._last.index != other._last.index:
            raise ValueError("last window index must match")
        combined = GradientNormAccumulator()
        combined.add_sum_squares(
            self._last.sum_squares_decimal,
            updates=self._last.updates,
            elements=self._last.elements,
        )
        combined.add_sum_squares(
            other._last.sum_squares_decimal,
            updates=other._last.updates,
            elements=other._last.elements,
        )
        partial = combined.sum_squares_decimal
        root = _ZERO if not partial else _CONTEXT.sqrt(partial)
        try:
            norm = float(root)
        except OverflowError:
            norm = float("inf")
        try:
            sum_squares = float(partial)
        except OverflowError:
            sum_squares = float("inf")
        self._last = WindowResult(
            index=self._last.index,
            norm=norm,
            sum_squares=sum_squares,
            updates=combined.updates,
            elements=combined.elements,
            sum_squares_decimal=partial,
        )

    @classmethod
    def combine(
        cls, shards: Iterable["StreamingGradientNorm"]
    ) -> "StreamingGradientNorm":
        """Combine independent shard streams without mutating any input."""
        iterator = iter(shards)
        try:
            combined = next(iterator).copy()
        except StopIteration:
            return cls()
        for shard in iterator:
            combined.merge(shard)
        return combined


GradientNormStats = StreamingGradientNorm
