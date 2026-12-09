"""Crash recovery: append-only event journal plus periodic snapshots.

Every *applied* event is appended to the journal before (or right after)
it touches the in-memory matrix, so a crash loses nothing. On restart,
`recover` loads the newest snapshot (matrix + dedup window + digest at a
journal offset) and replays the journal tail. The resulting metrics are
identical to a one-shot batch over the complete log.

Layout inside the storage directory::

    events.log       -- one JSON-encoded LabelEvent per line
    snapshot.json    -- latest checkpoint (written atomically)
"""

from __future__ import annotations

import json
import os
from typing import Optional

from .core import OnlineMetricsTracker
from .events import LabelEvent

JOURNAL_NAME = "events.log"
SNAPSHOT_NAME = "snapshot.json"


class JournalWriter:
    """Appends applied events and publishes atomic snapshots."""

    def __init__(self, directory: str, snapshot_every: int = 0) -> None:
        os.makedirs(directory, exist_ok=True)
        self._dir = directory
        self._journal_path = os.path.join(directory, JOURNAL_NAME)
        self._snapshot_path = os.path.join(directory, SNAPSHOT_NAME)
        self._out = open(self._journal_path, "a", encoding="utf-8")
        self._snapshot_every = snapshot_every
        self._since_snapshot = 0

    @property
    def since_snapshot(self) -> int:
        return self._since_snapshot

    def append(self, event: LabelEvent, tracker: Optional[OnlineMetricsTracker] = None) -> None:
        self._out.write(event.to_json() + "\n")
        self._out.flush()
        os.fsync(self._out.fileno())
        self._since_snapshot += 1
        if (
            tracker is not None
            and self._snapshot_every > 0
            and self._since_snapshot >= self._snapshot_every
        ):
            self.snapshot(tracker)

    def snapshot(self, tracker: OnlineMetricsTracker) -> None:
        state = tracker.to_snapshot()
        tmp = self._snapshot_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(state, fh, separators=(",", ":"))
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, self._snapshot_path)
        self._since_snapshot = 0

    def close(self) -> None:
        self._out.close()

    def __enter__(self) -> "JournalWriter":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def _read_events(path: str, skip: int = 0):
    with open(path, "r", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh):
            line = line.strip()
            if not line or lineno < skip:
                continue
            yield LabelEvent.from_json(line)


def recover(directory: str, dedup_window: int = 1 << 16) -> OnlineMetricsTracker:
    """Rebuild a tracker from snapshot + journal tail (or full replay)."""
    journal_path = os.path.join(directory, JOURNAL_NAME)
    snapshot_path = os.path.join(directory, SNAPSHOT_NAME)
    skip = 0
    if os.path.exists(snapshot_path):
        with open(snapshot_path, "r", encoding="utf-8") as fh:
            state = json.load(fh)
        tracker = OnlineMetricsTracker.from_snapshot(state, dedup_window=dedup_window)
        # The journal holds exactly the applied events in order, so the
        # snapshot's data_version is the absolute journal position.
        skip = tracker.data_version
    else:
        tracker = OnlineMetricsTracker(dedup_window=dedup_window)
    if os.path.exists(journal_path):
        for event in _read_events(journal_path, skip=skip):
            tracker.apply(event)
    return tracker
