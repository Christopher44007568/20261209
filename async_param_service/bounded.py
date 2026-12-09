"""Bounded buffering primitives.

The service must never rely on unbounded queues and must never silently drop
an update.  ``BoundedQueue`` therefore has a fixed capacity and exposes only
blocking/back-pressured operations: producers wait for room and consumers
wait for work.  A timeout surfaces as an explicit exception rather than a
lost item.
"""

from __future__ import annotations

import queue
import threading
from collections.abc import Iterator, Set
from typing import Generic, TypeVar

from .exceptions import AsyncParamError

T = TypeVar("T")


class BoundedQueue(Generic[T]):
    """Fixed-capacity FIFO queue with back-pressure and no silent drops."""

    def __init__(self, capacity: int, name: str = "bounded-queue") -> None:
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self.capacity = capacity
        self.name = name
        self._queue: queue.Queue[T] = queue.Queue(maxsize=capacity)
        self._dropped = 0
        self._enqueued = 0

    def put(self, item: T, timeout: float | None = None) -> None:
        """Block until room is available; never discard the item."""
        try:
            self._queue.put(item, block=True, timeout=timeout)
        except queue.Full as exc:
            self._dropped += 1
            raise AsyncParamError(
                f"{self.name}: back-pressure timeout; update not dropped but "
                "producer must retry"
            ) from exc
        self._enqueued += 1

    def get(self, timeout: float | None = None) -> T:
        return self._queue.get(block=True, timeout=timeout)

    def task_done(self) -> None:
        self._queue.task_done()

    def join(self) -> None:
        self._queue.join()

    def qsize(self) -> int:
        return self._queue.qsize()

    def empty(self) -> bool:
        return self._queue.empty()

    def full(self) -> bool:
        return self._queue.full()

    def drain(self) -> Iterator[T]:
        while not self._queue.empty():
            yield self._queue.get_nowait()
            self._queue.task_done()

    @property
    def stats(self) -> dict[str, int]:
        return {
            "capacity": self.capacity,
            "enqueued": self._enqueued,
            "dropped": self._dropped,
            "pending": self._queue.qsize(),
        }


class InFlightRegistry:
    """Bounded registry of updates currently being computed or pushed.

    The registry enforces back-pressure on concurrent in-flight work without
    any unbounded buffering.  Registration blocks when full; every
    registration is paired with exactly one release.
    """

    def __init__(self, capacity: int, name: str = "in-flight") -> None:
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self.capacity = capacity
        self.name = name
        self._cond = threading.Condition()
        self._items: set[object] = set()
        self._max_seen = 0

    def acquire(self, item: object, timeout: float | None = None) -> None:
        with self._cond:
            if not self._cond.wait_for(
                lambda: len(self._items) < self.capacity, timeout=timeout
            ):
                raise AsyncParamError(
                    f"{self.name}: back-pressure timeout"
                )
            if item in self._items:
                raise AsyncParamError(f"{name}: duplicate registration")
            self._items.add(item)
            self._max_seen = max(self._max_seen, len(self._items))

    def release(self, item: object) -> None:
        with self._cond:
            self._items.discard(item)
            self._cond.notify_all()

    def __contains__(self, item: object) -> bool:
        with self._cond:
            return item in self._items

    def __len__(self) -> int:
        with self._cond:
            return len(self._items)

    @property
    def max_seen(self) -> int:
        with self._cond:
            return self._max_seen

    @property
    def items(self) -> Set[object]:
        with self._cond:
            return set(self._items)
