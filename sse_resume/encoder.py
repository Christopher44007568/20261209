"""SSE wire-format encoder.

Produces compact frames: ``id: <id>`` and ``event: <type>`` lines are
only emitted when set, multi-line data is split into one ``data:``
line per row, and each frame ends with a single blank line.
"""

from __future__ import annotations

from typing import Optional


def encode_event(
    data: str,
    event_id: Optional[str] = None,
    event_type: Optional[str] = None,
) -> bytes:
    """Encode one event into its SSE wire representation."""
    parts = []
    if event_id is not None:
        parts.append(f"id: {event_id}\n")
    if event_type and event_type != "message":
        parts.append(f"event: {event_type}\n")
    for line in data.split("\n"):
        parts.append(f"data: {line}\n")
    parts.append("\n")
    return "".join(parts).encode("utf-8")


def encode_comment(text: str = "") -> bytes:
    """Encode a comment/heartbeat line (keeps connections alive)."""
    return f": {text}\n\n".encode("utf-8")


def encode_retry(retry_ms: int) -> bytes:
    """Encode a reconnection-time directive."""
    return f"retry: {retry_ms}\n\n".encode("utf-8")
