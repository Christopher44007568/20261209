"""Simulated transport for benchmarking reconnect behaviour.

A ``SimulatedLink`` models network RTT and delivers response bytes in
small, arbitrarily-split chunks (exercising half-frame handling). A
``TrafficMeter`` accounts every byte that crosses the wire in either
direction so recovery-traffic ratios can be verified independently.
"""

from __future__ import annotations

import time
from typing import Iterator, Optional

from .log import EventLog


class TrafficMeter:
    """Counts bytes sent and received on the wire."""

    def __init__(self) -> None:
        self.bytes_sent = 0
        self.bytes_received = 0

    @property
    def total(self) -> int:
        return self.bytes_sent + self.bytes_received

    def reset(self) -> None:
        self.bytes_sent = 0
        self.bytes_received = 0


class SimulatedLink:
    """Request/response link to an :class:`EventLog` with injected RTT."""

    def __init__(
        self,
        log: EventLog,
        meter: Optional[TrafficMeter] = None,
        rtt_ms: float = 0.0,
        chunk_size: int = 7,
        sleep: bool = True,
    ) -> None:
        self._log = log
        self.meter = meter or TrafficMeter()
        self.rtt_ms = rtt_ms
        self.chunk_size = max(1, chunk_size)
        self._sleep = sleep

    def stream_from(self, cursor: Optional[str]) -> Iterator[bytes]:
        """One round trip: resume request in, missing-event stream out.

        The request carries the ``Last-Event-ID`` cursor; the response
        contains only events after it. Yields wire chunks of at most
        ``chunk_size`` bytes so frames arrive split.
        """
        request = f"GET /stream\nLast-Event-ID: {cursor or ''}\n\n".encode("utf-8")
        self.meter.bytes_sent += len(request)
        if self._sleep and self.rtt_ms > 0:
            time.sleep(self.rtt_ms / 1000.0)
        payload = self._log.replay_from(cursor)
        self.meter.bytes_received += len(payload)
        for offset in range(0, len(payload), self.chunk_size):
            yield payload[offset : offset + self.chunk_size]
