"""Run-invalidating integrity guards.

The acceptance criteria state that parameter rollback, duplicate
accumulation or loss oscillation invalidate the entire speed-up result.
These guards centralize that policy: they never try to "heal" a violation
silently; they record evidence and raise :class:`IntegrityViolationError`.
"""

from __future__ import annotations

import math
import threading
from collections import deque
from dataclasses import dataclass, field
from typing import Deque

from .exceptions import IntegrityViolationError


@dataclass
class IntegrityGuard:
    """Detects parameter rollback and duplicate accumulation."""

    _lock: threading.Lock = field(default_factory=threading.Lock)
    _applied_ids: set[object] = field(default_factory=set)
    _last_version: int = -1
    _last_epoch: int = 0
    violations: list[str] = field(default_factory=list)

    def record_application(
        self, update_id: object, epoch: int, version: int
    ) -> None:
        """Mark one successfully applied update and verify monotonicity."""
        with self._lock:
            if update_id in self._applied_ids:
                self._fail(
                    f"duplicate accumulation of update {update_id!r}"
                )
            self._applied_ids.add(update_id)
            if epoch < self._last_epoch or (
                epoch == self._last_epoch and version <= self._last_version
            ):
                self._fail(
                    f"parameter rollback to epoch={epoch} version={version} "
                    f"after epoch={self._last_epoch} version="
                    f"{self._last_version}"
                )
            self._last_epoch = epoch
            self._last_version = version

    def record_rollback_attempt(self, detail: str) -> None:
        with self._lock:
            self._fail(f"stale worker attempted to write old params: {detail}")

    def _fail(self, message: str) -> None:
        self.violations.append(message)
        raise IntegrityViolationError(message)

    @property
    def valid(self) -> bool:
        with self._lock:
            return not self.violations


class LossOscillationGuard:
    """Flags non-converging loss behaviour.

    The guard tracks a rolling window of objective losses.  It trips when the
    oscillation amplitude (max-min relative spread) stays above
    ``relative_tolerance`` for ``window`` consecutive observations while the
    windowed mean is not trending downward, or when a single jump exceeds
    ``single_jump_tolerance``.  Plain decreasing loss with minor jitter is
    allowed.
    """

    def __init__(
        self,
        window: int = 8,
        relative_tolerance: float = 1e-3,
        single_jump_tolerance: float = 0.5,
        min_observations: int | None = None,
    ) -> None:
        if window < 3:
            raise ValueError("window must be >= 3")
        self.window = window
        self.relative_tolerance = relative_tolerance
        self.single_jump_tolerance = single_jump_tolerance
        self.min_observations = (
            window if min_observations is None else min_observations
        )
        self._losses: Deque[float] = deque(maxlen=window)
        self._lock = threading.Lock()
        self.violations: list[str] = []

    def observe(self, loss: float) -> None:
        if not math.isfinite(loss):
            self._fail(f"non-finite loss observed: {loss}")
            return
        with self._lock:
            if self._losses:
                previous = self._losses[-1]
                scale = max(abs(previous), 1e-12)
                if (loss - previous) / scale > self.single_jump_tolerance:
                    self._fail(
                        f"loss jumped from {previous:.6g} to {loss:.6g}"
                    )
                    return
            self._losses.append(loss)
            if len(self._losses) < self.min_observations:
                return
            low = min(self._losses)
            high = max(self._losses)
            spread = (high - low) / max(abs(low), 1e-12)
            if spread <= self.relative_tolerance:
                return
            half = len(self._losses) // 2
            first_mean = sum(list(self._losses)[:half]) / half
            second_mean = (
                sum(list(self._losses)[half:]) / (len(self._losses) - half)
            )
            if second_mean >= first_mean:
                self._fail(
                    "loss oscillates without downward trend: "
                    f"spread={spread:.3g} first_mean={first_mean:.6g} "
                    f"second_mean={second_mean:.6g}"
                )

    def _fail(self, message: str) -> None:
        self.violations.append(message)
        raise IntegrityViolationError(message)

    @property
    def valid(self) -> bool:
        with self._lock:
            return not self.violations
