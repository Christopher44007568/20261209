"""Thread-safe, order-preserving merge for fixed batches of inference results."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from threading import Lock
from typing import Generic, Hashable, Iterable, TypeVar, cast

RequestId = TypeVar("RequestId", bound=Hashable)
ValueT = TypeVar("ValueT")

_PENDING = 0
_READY = 1
_CANCELLED = 2
_EMITTED = 3
_MISSING = object()


class UnknownRequestError(KeyError):
    """Raised when a completion or cancellation references an unregistered ID."""


class SubmitOutcome(str, Enum):
    """Result of attempting to record one completion."""

    ACCEPTED = "accepted"
    DUPLICATE = "duplicate"
    CANCELLED = "cancelled"


class CancelOutcome(str, Enum):
    """Result of attempting to cancel one request."""

    CANCELLED = "cancelled"
    ALREADY_CANCELLED = "already_cancelled"
    ALREADY_RETURNED = "already_returned"


class MergedResult(Generic[RequestId, ValueT]):
    """One result placed at its original batch position."""

    __slots__ = ("ordinal", "request_id", "value")

    def __init__(self, ordinal: int, request_id: RequestId, value: ValueT) -> None:
        self.ordinal = ordinal
        self.request_id = request_id
        self.value = value

    def __repr__(self) -> str:
        return (
            f"MergedResult(ordinal={self.ordinal!r}, "
            f"request_id={self.request_id!r}, value={self.value!r})"
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, MergedResult):
            return NotImplemented
        return (
            self.ordinal == other.ordinal
            and self.request_id == other.request_id
            and self.value == other.value
        )


@dataclass(frozen=True, slots=True)
class MergeStats:
    """Point-in-time counters for observability and invariant checks."""

    accepted: int
    duplicate_submissions: int
    cancellations: int
    cancelled_after_completion: int
    emitted: int
    pending: int
    buffered: int


class BatchResultMerger(Generic[RequestId, ValueT]):
    """Merge completions into the original request order by request ID.

    A batch is registered once with its ordered request IDs. Completions may
    arrive in any order. ``take_ready()`` returns the longest contiguous prefix
    that is complete, placing every value at its original ordinal.

    The first completion for an ID wins. Duplicate completions never produce a
    second value, and a request cancelled before it is returned never produces
    a value. Cancellation of a buffered completion discards that value.
    """

    __slots__ = (
        "_request_ids",
        "_index_by_id",
        "_states",
        "_values",
        "_cursor",
        "_pending",
        "_buffered",
        "_accepted",
        "_duplicates",
        "_cancellations",
        "_cancelled_after_completion",
        "_emitted",
        "_lock",
    )

    def __init__(self, request_ids: Iterable[RequestId]) -> None:
        ids = tuple(request_ids)
        index_by_id: dict[RequestId, int] = {}
        for ordinal, request_id in enumerate(ids):
            if request_id in index_by_id:
                raise ValueError(f"duplicate request id in batch: {request_id!r}")
            index_by_id[request_id] = ordinal

        self._request_ids = ids
        self._index_by_id = index_by_id
        self._states = bytearray(len(ids))
        self._values: list[ValueT | None] = [None] * len(ids)
        self._cursor = 0
        self._pending = len(ids)
        self._buffered = 0
        self._accepted = 0
        self._duplicates = 0
        self._cancellations = 0
        self._cancelled_after_completion = 0
        self._emitted = 0
        self._lock = Lock()

    @property
    def request_ids(self) -> tuple[RequestId, ...]:
        return self._request_ids

    @property
    def next_ordinal(self) -> int:
        with self._lock:
            return self._cursor

    @property
    def is_resolved(self) -> bool:
        """True when every request has completed or been cancelled."""

        with self._lock:
            return self._pending == 0

    @property
    def is_drained(self) -> bool:
        """True when every returnable result has been consumed."""

        with self._lock:
            return self._pending == 0 and self._buffered == 0

    def __len__(self) -> int:
        return len(self._request_ids)

    def snapshot(self) -> MergeStats:
        with self._lock:
            return MergeStats(
                accepted=self._accepted,
                duplicate_submissions=self._duplicates,
                cancellations=self._cancellations,
                cancelled_after_completion=self._cancelled_after_completion,
                emitted=self._emitted,
                pending=self._pending,
                buffered=self._buffered,
            )

    def submit(self, request_id: RequestId, value: ValueT) -> SubmitOutcome:
        """Record one completion, returning whether it was newly accepted."""

        with self._lock:
            ordinal = self._index_by_id.get(request_id, _MISSING)
            if ordinal is _MISSING:
                raise UnknownRequestError(request_id)

            state = self._states[ordinal]
            if state == _PENDING:
                self._states[ordinal] = _READY
                self._values[ordinal] = value
                self._pending -= 1
                self._buffered += 1
                self._accepted += 1
                return SubmitOutcome.ACCEPTED

            self._duplicates += 1
            if state == _CANCELLED:
                return SubmitOutcome.CANCELLED
            return SubmitOutcome.DUPLICATE

    def cancel(self, request_id: RequestId) -> CancelOutcome:
        """Cancel a request unless its value was already returned."""

        with self._lock:
            ordinal = self._index_by_id.get(request_id, _MISSING)
            if ordinal is _MISSING:
                raise UnknownRequestError(request_id)

            state = self._states[ordinal]
            if state == _CANCELLED:
                return CancelOutcome.ALREADY_CANCELLED
            if state == _EMITTED:
                return CancelOutcome.ALREADY_RETURNED

            if state == _PENDING:
                self._pending -= 1
            else:
                self._values[ordinal] = None
                self._buffered -= 1
                self._cancelled_after_completion += 1

            self._states[ordinal] = _CANCELLED
            self._cancellations += 1
            return CancelOutcome.CANCELLED

    def take_ready(self) -> list[MergedResult[RequestId, ValueT]]:
        """Return and consume the next contiguous run of available results."""

        with self._lock:
            cursor = self._cursor
            limit = len(self._request_ids)
            if cursor == limit:
                return []

            states = self._states
            values = self._values
            request_ids = self._request_ids
            end = cursor
            output: list[MergedResult[RequestId, ValueT]] = []

            while end < limit:
                state = states[end]
                if state == _CANCELLED:
                    end += 1
                    continue
                if state == _PENDING:
                    break
                if state == _READY:
                    value = cast(ValueT, values[end])
                    output.append(MergedResult(end, request_ids[end], value))
                    states[end] = _EMITTED
                    values[end] = None
                    end += 1
                    continue
                break

            self._cursor = end
            emitted = len(output)
            self._buffered -= emitted
            self._emitted += emitted
            return output
