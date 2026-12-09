"""Exactly-once SSE resume client.

The client owns an :class:`SSEDecoder`, tracks the last consumed event
ID, and deduplicates on delivery so each message is consumed at most
once -- even when a reconnect replays overlapping events. On reconnect
it presents ``last_event_id`` as the resume cursor so the server only
sends what is missing.
"""

from __future__ import annotations

from collections import deque
from typing import List, Optional

from .decoder import Event, SSEDecoder


class ResumeClient:
    """Stateful SSE consumer with exactly-once delivery and resume support."""

    def __init__(self, dedup_window: int = 4096) -> None:
        self._decoder = SSEDecoder()
        self._seen: set[str] = set()
        self._seen_order: deque[str] = deque()
        self._dedup_window = dedup_window
        self.received: List[Event] = []
        self.duplicates_skipped = 0

    @property
    def last_event_id(self) -> str:
        """Cursor to send as ``Last-Event-ID`` when reconnecting."""
        return self._decoder.last_event_id

    @property
    def retry_ms(self) -> Optional[int]:
        return self._decoder.retry_ms

    def ingest(self, chunk: bytes) -> List[Event]:
        """Feed raw bytes; returns newly accepted events (dedup applied)."""
        accepted: List[Event] = []
        for event in self._decoder.feed(chunk):
            if self._is_duplicate(event.event_id):
                self.duplicates_skipped += 1
                continue
            self._remember(event.event_id)
            self.received.append(event)
            accepted.append(event)
        return accepted

    def finish(self) -> List[Event]:
        """Flush the decoder at end-of-stream, applying the same dedup."""
        accepted: List[Event] = []
        for event in self._decoder.finish():
            if self._is_duplicate(event.event_id):
                self.duplicates_skipped += 1
                continue
            self._remember(event.event_id)
            self.received.append(event)
            accepted.append(event)
        return accepted

    def _is_duplicate(self, event_id: str) -> bool:
        return bool(event_id) and event_id in self._seen

    def _remember(self, event_id: str) -> None:
        if not event_id:
            return
        self._seen.add(event_id)
        self._seen_order.append(event_id)
        while len(self._seen_order) > self._dedup_window:
            self._seen.discard(self._seen_order.popleft())
