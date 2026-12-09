"""Edge-side submission helper.

`Submitter` turns a raw observation stream (new labels, re-submissions,
corrections, retractions) into well-formed `LabelEvent`s. Per-sample
memory lives here, at the edge -- deliberately outside the metrics
component, whose state budget grows only with the number of classes.

* first observation of a sample        -> plain event
* identical re-observation             -> no event (content-level no-op)
* different label for the same sample  -> correction event carrying
  ``replaces`` with the previously submitted label
* retraction                           -> retraction event

The submitter owns a monotonically increasing ``seq`` per producer, which
is what allows the tracker to dedup deliveries with fixed memory.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

from .events import LabelEvent


class Submitter:
    def __init__(self, start_seq: int = 0) -> None:
        self._next_seq = start_seq
        self._current: Dict[str, Tuple[str, str]] = {}

    def _emit(
        self,
        sample_id: str,
        y_true: Optional[str],
        y_pred: Optional[str],
        replaces: Optional[Tuple[str, str]],
    ) -> LabelEvent:
        event = LabelEvent(
            seq=self._next_seq,
            sample_id=sample_id,
            y_true=y_true,
            y_pred=y_pred,
            replaces=replaces,
        )
        self._next_seq += 1
        return event

    def submit(self, sample_id: str, y_true: str, y_pred: str) -> Optional[LabelEvent]:
        """Submit a label; returns None if it changes nothing."""
        previous = self._current.get(sample_id)
        label = (y_true, y_pred)
        if previous == label:
            return None
        event = self._emit(sample_id, y_true, y_pred, previous)
        self._current[sample_id] = label
        return event

    def retract(self, sample_id: str) -> Optional[LabelEvent]:
        """Withdraw the current label of a sample, if any."""
        previous = self._current.pop(sample_id, None)
        if previous is None:
            return None
        return self._emit(sample_id, None, None, previous)

    def feed(self, observations) -> List[LabelEvent]:
        """Convert ``(sample_id, y_true, y_pred)`` triples to events."""
        events = []
        for sample_id, y_true, y_pred in observations:
            event = self.submit(sample_id, y_true, y_pred)
            if event is not None:
                events.append(event)
        return events
