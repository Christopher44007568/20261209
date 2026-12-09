"""Deterministic activation-memory accounting.

The core runtime is framework-free and stores tensors as nested Python lists.
Memory is therefore reported as logical tensor bytes (``numel * dtype_bytes``),
the same accounting used by frameworks for activation/gradient storage.  The
ledger is deliberately explicit: every dynamic tensor allocation has a matching
release, and a step is not allowed to finish with live activation workspace.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Iterator, Optional


def tensor_nbytes(shape: tuple[int, ...], dtype_bytes: int = 4) -> int:
    count = 1
    for dim in shape:
        if dim < 0:
            raise ValueError(f"invalid tensor shape: {shape!r}")
        count *= dim
    return count * dtype_bytes


@dataclass
class Allocation:
    """A ledger-owned dynamic tensor allocation."""

    ledger: "MemoryLedger"
    nbytes: int
    role: str
    phase: str
    released: bool = False

    def release(self) -> None:
        if self.released:
            return
        self.released = True
        self.ledger._release(self.nbytes, self.role)


@dataclass
class MemorySnapshot:
    fixed_bytes: int
    live_dynamic_bytes: int
    peak_dynamic_bytes: int
    peak_total_bytes: int
    phase: str
    phase_peaks: dict[str, int] = field(default_factory=dict)
    allocations: int = 0
    releases: int = 0

    def as_dict(self) -> dict[str, int | str | dict[str, int]]:
        return {
            "fixed_bytes": self.fixed_bytes,
            "live_dynamic_bytes": self.live_dynamic_bytes,
            "peak_dynamic_bytes": self.peak_dynamic_bytes,
            "peak_total_bytes": self.peak_total_bytes,
            "phase": self.phase,
            "phase_peaks": dict(self.phase_peaks),
            "allocations": self.allocations,
            "releases": self.releases,
        }


class MemoryLedger:
    """High-water mark tracker for one training process."""

    def __init__(self, dtype_bytes: int = 4) -> None:
        if dtype_bytes <= 0:
            raise ValueError("dtype_bytes must be positive")
        self.dtype_bytes = int(dtype_bytes)
        self.fixed_bytes = 0
        self.dynamic_live = 0
        self.dynamic_peak = 0
        self.step_dynamic_peak = 0
        self.phase = "idle"
        self.phase_peaks: dict[str, int] = {}
        self.allocations = 0
        self.releases = 0
        self._step_active = False

    def add_fixed_bytes(self, nbytes: int, role: str = "model_state") -> None:
        if nbytes < 0:
            raise ValueError("fixed bytes cannot be negative")
        self.fixed_bytes += int(nbytes)
        self._observe(role="fixed:" + role)

    def fixed_for_shapes(self, shapes: Iterator[tuple[int, ...]] | list[tuple[int, ...]]) -> int:
        total = 0
        for shape in shapes:
            total += tensor_nbytes(shape, self.dtype_bytes)
        self.add_fixed_bytes(total)
        return total

    def begin_step(self) -> None:
        if self._step_active:
            raise RuntimeError("memory step was not closed")
        if self.dynamic_live != 0:
            raise RuntimeError(f"dynamic memory leaked between steps: {self.dynamic_live} bytes")
        self._step_active = True
        self.step_dynamic_peak = 0
        self.phase_peaks.clear()
        self.phase = "step"

    def end_step(self) -> MemorySnapshot:
        if not self._step_active:
            raise RuntimeError("memory step was not begun")
        if self.dynamic_live != 0:
            raise RuntimeError(f"dynamic activation memory not released: {self.dynamic_live} bytes")
        self._step_active = False
        snapshot = self.snapshot()
        self.phase = "idle"
        return snapshot

    def allocate(
        self,
        rows: int,
        cols: Optional[int] = None,
        *,
        shape: Optional[tuple[int, ...]] = None,
        role: str = "activation",
    ) -> Allocation:
        if shape is None:
            if cols is None:
                shape = (rows,)
            else:
                shape = (rows, cols)
        nbytes = tensor_nbytes(shape, self.dtype_bytes)
        self.dynamic_live += nbytes
        self.allocations += 1
        self.dynamic_peak = max(self.dynamic_peak, self.dynamic_live)
        self.step_dynamic_peak = max(self.step_dynamic_peak, self.dynamic_live)
        self._observe(role=role)
        return Allocation(self, nbytes, role, self.phase)

    def _release(self, nbytes: int, role: str) -> None:
        self.dynamic_live -= nbytes
        self.releases += 1
        if self.dynamic_live < 0:
            raise RuntimeError(f"memory ledger underflow while releasing {role}: {self.dynamic_live}")

    def _observe(self, *, role: str) -> None:
        total = self.fixed_bytes + self.dynamic_live
        previous = self.phase_peaks.get(self.phase, 0)
        self.phase_peaks[self.phase] = max(previous, total)

    @contextmanager
    def phase_context(self, name: str) -> Iterator[None]:
        old = self.phase
        self.phase = name
        try:
            self._observe(role="phase-enter")
            yield
        finally:
            self.phase = old
            self._observe(role="phase-exit")

    def snapshot(self) -> MemorySnapshot:
        return MemorySnapshot(
            fixed_bytes=self.fixed_bytes,
            live_dynamic_bytes=self.dynamic_live,
            peak_dynamic_bytes=self.step_dynamic_peak if self._step_active else self.dynamic_peak,
            peak_total_bytes=self.fixed_bytes
            + (self.step_dynamic_peak if self._step_active else self.dynamic_peak),
            phase=self.phase,
            phase_peaks=dict(self.phase_peaks),
            allocations=self.allocations,
            releases=self.releases,
        )

    def reset_cumulative_peaks(self) -> None:
        self.dynamic_peak = 0
        self.step_dynamic_peak = 0
        self.phase_peaks.clear()
