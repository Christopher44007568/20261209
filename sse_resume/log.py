"""Server-side append-only event log with cursor-based replay.

The log assigns monotonically increasing, zero-padded string IDs so
cursors are lexicographically comparable and survive reconnections.
``replay_from`` returns the encoded wire bytes of exactly the events
the client is missing -- never the whole log -- which keeps recovery
traffic close to the missing content size.
"""

from __future__ import annotations

from typing import List, Optional

from .decoder import Event
from .encoder import encode_event


class UnknownCursorError(KeyError):
    """Raised when a resume cursor is not present in the log."""


class EventLog:
    """In-memory event log; stands in for the server's event store."""

    def __init__(self, id_width: int = 6) -> None:
        self._id_width = id_width
        self._events: List[Event] = []
        self._index: dict[str, int] = {}

    def __len__(self) -> int:
        return len(self._events)

    @property
    def events(self) -> List[Event]:
        return list(self._events)

    def append(self, data: str, event_type: str = "message") -> Event:
        event_id = f"{len(self._events) + 1:0{self._id_width}d}"
        event = Event(data=data, event_id=event_id, event_type=event_type)
        self._index[event_id] = len(self._events)
        self._events.append(event)
        return event

    def missing_after(self, cursor: Optional[str]) -> List[Event]:
        """Return the events strictly after ``cursor`` (empty cursor = all)."""
        if not cursor:
            return list(self._events)
        position = self._index.get(cursor)
        if position is None:
            raise UnknownCursorError(cursor)
        return self._events[position + 1 :]

    def replay_from(self, cursor: Optional[str]) -> bytes:
        """Encode only the events after ``cursor`` for a resume response."""
        return b"".join(
            encode_event(e.data, e.event_id, e.event_type)
            for e in self.missing_after(cursor)
        )

    def encode_all(self) -> bytes:
        """Encode the full log (baseline for naive full-replay comparison)."""
        return b"".join(
            encode_event(e.data, e.event_id, e.event_type) for e in self._events
        )
