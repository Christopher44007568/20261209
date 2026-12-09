"""Incremental Server-Sent Events decoder (WHATWG SSE semantics).

Feeds arbitrary byte chunks (frames may be split anywhere, including
mid-line and mid-CRLF) and yields completed events. Handles comment
lines (heartbeats), multi-line ``data:`` fields, event IDs, custom
event types and ``retry:`` directives.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

_LF = 0x0A
_CR = 0x0D
_COLON = 0x3A


@dataclass(frozen=True)
class Event:
    """One dispatched SSE event."""

    data: str
    event_id: str
    event_type: str = "message"


class SSEDecoder:
    """Streaming SSE parser.

    Usage::

        decoder = SSEDecoder()
        for chunk in byte_stream:
            for event in decoder.feed(chunk):
                handle(event)

    ``last_event_id`` tracks the most recently dispatched event ID and
    is suitable for the ``Last-Event-ID`` resume header. ``retry_ms``
    reflects the latest ``retry:`` directive from the server.
    """

    __slots__ = (
        "_buf",
        "_data_lines",
        "_event_type",
        "_pending_id",
        "last_event_id",
        "retry_ms",
    )

    def __init__(self) -> None:
        self._buf = bytearray()
        self._data_lines: List[str] = []
        self._event_type: str = ""
        self._pending_id: Optional[str] = None
        self.last_event_id: str = ""
        self.retry_ms: Optional[int] = None

    def feed(self, chunk: bytes) -> List[Event]:
        """Consume a chunk of bytes; return events completed by it."""
        if not chunk:
            return []
        buf = self._buf
        buf += chunk
        if _CR not in buf:
            return self._feed_lf_only(buf)
        events: List[Event] = []
        start = 0
        i = 0
        n = len(buf)
        while i < n:
            byte = buf[i]
            if byte == _LF:
                event = self._process_line(bytes(buf[start:i]))
                if event is not None:
                    events.append(event)
                i += 1
                start = i
            elif byte == _CR:
                if i + 1 >= n:
                    break  # half frame: CR may be half of a CRLF pair
                event = self._process_line(bytes(buf[start:i]))
                if event is not None:
                    events.append(event)
                i += 1
                if buf[i] == _LF:
                    i += 1
                start = i
            else:
                i += 1
        del buf[:start]
        return events

    def _feed_lf_only(self, buf: bytearray) -> List[Event]:
        """Fast path when no CR is pending: split purely on LF."""
        lines = bytes(buf).split(b"\n")
        tail = lines.pop()  # bytes after the last LF: incomplete line
        del buf[: len(buf) - len(tail)]
        events: List[Event] = []
        for line in lines:
            event = self._process_line(line)
            if event is not None:
                events.append(event)
        return events

    def finish(self) -> List[Event]:
        """Flush at end-of-stream: process any trailing unterminated line."""
        events: List[Event] = []
        if self._buf:
            line = bytes(self._buf)
            if line.endswith(b"\r"):
                line = line[:-1]
            self._buf.clear()
            event = self._process_line(line)
            if event is not None:
                events.append(event)
        # A stream ending right after a data line (no blank line) still
        # dispatches, matching common server behaviour on close.
        event = self._dispatch()
        if event is not None:
            events.append(event)
        return events

    def _process_line(self, line: bytes) -> Optional[Event]:
        if not line:
            return self._dispatch()
        if line[0] == _COLON:
            return None  # comment / heartbeat: ignored
        field, sep, value = line.partition(b":")
        if sep and value[:1] == b" ":
            value = value[1:]
        if field == b"data":
            self._data_lines.append(value.decode("utf-8"))
        elif field == b"id":
            if b"\x00" not in value:
                self._pending_id = value.decode("utf-8")
        elif field == b"event":
            self._event_type = value.decode("utf-8")
        elif field == b"retry":
            try:
                retry = int(value)
            except ValueError:
                pass
            else:
                if retry >= 0:
                    self.retry_ms = retry
        # Unknown fields are ignored per spec.
        return None

    def _dispatch(self) -> Optional[Event]:
        if self._pending_id is not None:
            self.last_event_id = self._pending_id
            self._pending_id = None
        if not self._data_lines:
            # Events without data are not dispatched, but the ID latches.
            self._event_type = ""
            return None
        event = Event(
            data="\n".join(self._data_lines),
            event_id=self.last_event_id,
            event_type=self._event_type or "message",
        )
        self._data_lines.clear()
        self._event_type = ""
        return event
