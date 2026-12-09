"""Incremental, exactly-once classification metrics tracker.

State budget: the tracker's state is a CxC confusion matrix plus a class
index plus a fixed-size dedup window -- it grows with the number of
classes only, never with the number of samples or events.

Exactly-once for duplicates is provided by `SequenceDedup`: a high-water
mark plus a fixed bitmap window. Events arriving more than ``window``
positions behind the watermark cannot be distinguished from duplicates;
size the window above the maximum expected reordering distance.
"""

from __future__ import annotations

import json
from typing import Dict, Iterable, List, Optional

from .events import DigestChain, LabelEvent


class SequenceDedup:
    """Fixed-memory exactly-once filter over non-negative sequence numbers."""

    __slots__ = ("window", "watermark", "bitmap")

    def __init__(self, window: int = 1 << 16) -> None:
        if window <= 0:
            raise ValueError("window must be positive")
        self.window = window
        self.watermark = -1
        self.bitmap = 0

    def check_and_mark(self, seq: int) -> bool:
        """Return True the first time ``seq`` is seen, False afterwards."""
        if seq <= self.watermark:
            return False
        offset = seq - self.watermark - 1
        if offset >= self.window:
            # Jump the window forward; seqs left behind are now treated as
            # duplicates. This is the documented memory/ordering trade-off.
            shift = offset - self.window + 1
            self.watermark += shift
            self.bitmap >>= shift
            offset = self.window - 1
        bit = 1 << offset
        if self.bitmap & bit:
            return False
        self.bitmap |= bit
        while self.bitmap & 1:
            self.bitmap >>= 1
            self.watermark += 1
        return True

    def to_state(self) -> dict:
        return {"watermark": self.watermark, "bitmap": hex(self.bitmap)}

    @classmethod
    def from_state(cls, state: dict, window: int) -> "SequenceDedup":
        dedup = cls(window)
        dedup.watermark = int(state["watermark"])
        dedup.bitmap = int(state["bitmap"], 16)
        return dedup


class OnlineMetricsTracker:
    """Applies label events to a confusion matrix in O(1) per event."""

    def __init__(
        self,
        classes: Optional[Iterable[str]] = None,
        dedup_window: int = 1 << 16,
    ) -> None:
        self._classes: List[str] = []
        self._index: Dict[str, int] = {}
        self._matrix: List[List[int]] = []
        self._dedup = SequenceDedup(dedup_window)
        self._digest = DigestChain()
        self.data_version = 0
        self.total = 0
        for label in classes or ():
            self._ensure_class(label)

    @property
    def classes(self) -> List[str]:
        return list(self._classes)

    @property
    def digest(self) -> str:
        return self._digest.hexdigest()

    def _ensure_class(self, label: str) -> int:
        idx = self._index.get(label)
        if idx is not None:
            return idx
        idx = len(self._classes)
        self._classes.append(label)
        self._index[label] = idx
        for row in self._matrix:
            row.append(0)
        self._matrix.append([0] * (idx + 1))
        return idx

    def _add(self, y_true: str, y_pred: str, delta: int) -> None:
        row = self._ensure_class(y_true)
        col = self._ensure_class(y_pred)
        self._matrix[row][col] += delta
        self.total += delta

    def apply(self, event: LabelEvent) -> bool:
        """Apply one event. Returns False if it is a duplicate delivery."""
        if not self._dedup.check_and_mark(event.seq):
            return False
        if event.replaces is not None:
            self._add(event.replaces[0], event.replaces[1], -1)
        if event.y_true is not None:
            self._add(event.y_true, event.y_pred, +1)
        self._digest.add(event)
        self.data_version += 1
        return True

    def matrix(self) -> List[List[int]]:
        return [row[:] for row in self._matrix]

    # -- checkpointing -------------------------------------------------

    def to_snapshot(self) -> dict:
        return {
            "classes": self.classes,
            "matrix": self.matrix(),
            "data_version": self.data_version,
            "total": self.total,
            "digest": self._digest.state(),
            "dedup": self._dedup.to_state(),
        }

    @classmethod
    def from_snapshot(cls, snapshot: dict, dedup_window: int = 1 << 16) -> "OnlineMetricsTracker":
        tracker = cls(classes=snapshot["classes"], dedup_window=dedup_window)
        tracker._matrix = [list(map(int, row)) for row in snapshot["matrix"]]
        tracker.data_version = int(snapshot["data_version"])
        tracker.total = int(snapshot["total"])
        tracker._digest = DigestChain.from_state(snapshot["digest"])
        tracker._dedup = SequenceDedup.from_state(snapshot["dedup"], dedup_window)
        return tracker

    def state_bytes(self) -> int:
        """Size of the serialized checkpoint; grows only with #classes."""
        return len(json.dumps(self.to_snapshot(), separators=(",", ":")).encode("utf-8"))
