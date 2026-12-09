"""Metric computation and versioned, traceable report snapshots.

`compute_metrics` is the single source of truth for accuracy / precision /
recall; both the online tracker and the one-shot batch path funnel their
confusion matrix through it, so the two can never drift apart.

`ReportRefresher` allows delayed refresh: derived metrics are recomputed
at most every ``interval`` applied events. Every snapshot carries the
``data_version`` and event ``digest`` it reflects, so staleness is
explicit and any report is traceable back to the exact event set.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional


def _safe_div(num: float, den: float) -> float:
    return num / den if den else 0.0


def compute_metrics(classes: List[str], matrix: List[List[int]]) -> Dict:
    """Derive accuracy/precision/recall from a confusion matrix."""
    total = sum(sum(row) for row in matrix)
    correct = sum(matrix[i][i] for i in range(len(classes)))
    per_class: Dict[str, Dict[str, float]] = {}
    supports: List[int] = []
    precisions: List[float] = []
    recalls: List[float] = []
    for i, label in enumerate(classes):
        tp = matrix[i][i]
        support = sum(matrix[i])
        predicted = sum(matrix[r][i] for r in range(len(classes)))
        precision = _safe_div(tp, predicted)
        recall = _safe_div(tp, support)
        f1 = _safe_div(2 * precision * recall, precision + recall)
        per_class[label] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support,
        }
        supports.append(support)
        precisions.append(precision)
        recalls.append(recall)
    n = len(classes)
    macro_precision = sum(precisions) / n if n else 0.0
    macro_recall = sum(recalls) / n if n else 0.0
    weighted_precision = _safe_div(
        sum(p * s for p, s in zip(precisions, supports)), total
    )
    weighted_recall = _safe_div(
        sum(r * s for r, s in zip(recalls, supports)), total
    )
    return {
        "accuracy": _safe_div(correct, total),
        "total": total,
        "per_class": per_class,
        "macro": {"precision": macro_precision, "recall": macro_recall},
        "weighted": {"precision": weighted_precision, "recall": weighted_recall},
        "micro": {
            "precision": _safe_div(correct, total),
            "recall": _safe_div(correct, total),
        },
    }


@dataclass(frozen=True)
class Report:
    """An immutable, traceable metrics snapshot."""

    data_version: int
    digest: str
    metrics: Dict
    event_count: int = field(compare=False, default=0)

    def to_dict(self) -> Dict:
        return {
            "data_version": self.data_version,
            "digest": self.digest,
            "event_count": self.event_count,
            "metrics": self.metrics,
        }


class ReportRefresher:
    """Delayed-refresh policy over an `OnlineMetricsTracker`."""

    def __init__(self, tracker, interval: int = 1) -> None:
        if interval <= 0:
            raise ValueError("interval must be positive")
        self._tracker = tracker
        self._interval = interval
        self._latest: Optional[Report] = None
        self._refreshed_at = 0

    def maybe_refresh(self) -> Optional[Report]:
        """Refresh if at least ``interval`` events arrived since last time."""
        if self._tracker.data_version - self._refreshed_at >= self._interval:
            return self.refresh()
        return self._latest

    def refresh(self) -> Report:
        tracker = self._tracker
        self._latest = Report(
            data_version=tracker.data_version,
            digest=tracker.digest,
            metrics=compute_metrics(tracker.classes, tracker.matrix()),
            event_count=tracker.data_version,
        )
        self._refreshed_at = tracker.data_version
        return self._latest

    @property
    def latest(self) -> Optional[Report]:
        return self._latest

    @property
    def staleness(self) -> int:
        """Applied events not yet reflected in the latest report."""
        return self._tracker.data_version - self._refreshed_at
