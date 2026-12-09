"""One-shot batch reference computation.

This is the ground-truth oracle for the online tracker. It is implemented
independently on purpose: instead of applying deltas, it resolves the
final effective label of every sample from the full event log and builds
the confusion matrix from those resolved labels. Derived metrics still
come from `report.compute_metrics`, the single shared metric definition.

Resolution rules per sample (events ordered by ``seq``):

* a plain event sets the current label; an identical re-submission of the
  current label is a no-op (never counted twice);
* a correction (``replaces`` set) supersedes the previous submission and
  installs the new label; a retraction (``replaces`` set, no new label)
  withdraws it;
* events are deduplicated by ``seq`` first, so duplicate deliveries never
  reach the resolver.

For well-formed logs (corrections explicitly marked via ``replaces``) this
resolution agrees exactly with the tracker's commutative delta semantics,
regardless of arrival order.
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Tuple

from .events import DigestChain, LabelEvent
from .report import Report, compute_metrics


def dedup_events(events: Iterable[LabelEvent]) -> List[LabelEvent]:
    """Drop duplicate deliveries (same ``seq``), keep first occurrence."""
    seen = set()
    unique = []
    for event in events:
        if event.seq in seen:
            continue
        seen.add(event.seq)
        unique.append(event)
    return unique


def resolve_labels(events: Iterable[LabelEvent]) -> Dict[str, Tuple[str, str]]:
    """Resolve the final effective (y_true, y_pred) per sample."""
    by_sample: Dict[str, List[LabelEvent]] = {}
    for event in dedup_events(events):
        by_sample.setdefault(event.sample_id, []).append(event)
    resolved: Dict[str, Tuple[str, str]] = {}
    for sample_id, sample_events in by_sample.items():
        current: Optional[Tuple[str, str]] = None
        for event in sorted(sample_events, key=lambda e: e.seq):
            if event.replaces is not None:
                current = None
                if event.y_true is not None:
                    current = (event.y_true, event.y_pred)
            else:
                label = (event.y_true, event.y_pred)
                if current is None or current == label:
                    current = label
                else:
                    # Conflicting unmarked re-submission: latest wins.
                    current = label
        if current is not None:
            resolved[sample_id] = current
    return resolved


def build_matrix(
    resolved: Dict[str, Tuple[str, str]]
) -> Tuple[List[str], List[List[int]]]:
    classes: List[str] = []
    index: Dict[str, int] = {}
    matrix: List[List[int]] = []

    def ensure(label: str) -> int:
        idx = index.get(label)
        if idx is None:
            idx = len(classes)
            classes.append(label)
            index[label] = idx
            for row in matrix:
                row.append(0)
            matrix.append([0] * (idx + 1))
        return idx

    for y_true, y_pred in resolved.values():
        matrix[ensure(y_true)][ensure(y_pred)] += 1
    return classes, matrix


def compute_batch_report(events: Iterable[LabelEvent]) -> Report:
    """One-shot report over a complete event log."""
    events = list(events)
    unique = dedup_events(events)
    classes, matrix = build_matrix(resolve_labels(unique))
    # Align the class universe with the online tracker: any label that
    # appeared in an effective event is a known class, even if its final
    # resolved count is zero.
    known = set(classes)
    extra: List[str] = []
    for event in unique:
        for label in (event.y_true, event.y_pred):
            if label is not None and label not in known:
                known.add(label)
                extra.append(label)
        if event.replaces is not None:
            for label in event.replaces:
                if label not in known:
                    known.add(label)
                    extra.append(label)
    if extra:
        offset = len(classes)
        classes = classes + extra
        size = len(classes)
        for row in matrix:
            row.extend([0] * len(extra))
        matrix.extend([[0] * size for _ in range(offset, size)])
    digest = DigestChain()
    for event in unique:
        digest.add(event)
    return Report(
        data_version=len(unique),
        digest=digest.hexdigest(),
        metrics=compute_metrics(classes, matrix),
        event_count=len(unique),
    )
