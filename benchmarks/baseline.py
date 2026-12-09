"""Naive sort-and-filter reference used to quantify the optimized merger."""

from __future__ import annotations

from threading import Lock
from typing import Generic, Hashable, Iterable, TypeVar

from batch_merge import (
    CancelOutcome,
    MergedResult,
    SubmitOutcome,
    UnknownRequestError,
)

RequestId = TypeVar("RequestId", bound=Hashable)
ValueT = TypeVar("ValueT")
_MISSING = object()


class SortingBaseline(Generic[RequestId, ValueT]):
    """Buffer completions, then sort and filter the whole buffer on every drain.

    This is a common straightforward implementation. It is correct, but its
    cost grows with the number of buffered completions on every ``take_ready``.
    """

    __slots__ = (
        "_index_by_id",
        "_size",
        "_seen",
        "_cancelled",
        "_cancelled_ordinals",
        "_returned",
        "_cursor",
        "_buffer",
        "_lock",
    )

    def __init__(self, request_ids: Iterable[RequestId]) -> None:
        index_by_id: dict[RequestId, int] = {}
        for ordinal, request_id in enumerate(request_ids):
            if request_id in index_by_id:
                raise ValueError(f"duplicate request id in batch: {request_id!r}")
            index_by_id[request_id] = ordinal
        self._index_by_id = index_by_id
        self._size = len(index_by_id)
        self._seen: set[RequestId] = set()
        self._cancelled: set[RequestId] = set()
        self._cancelled_ordinals: set[int] = set()
        self._returned: set[RequestId] = set()
        self._cursor = 0
        self._buffer: list[tuple[int, RequestId, ValueT]] = []
        self._lock = Lock()

    def submit(self, request_id: RequestId, value: ValueT) -> SubmitOutcome:
        with self._lock:
            ordinal = self._index_by_id.get(request_id, _MISSING)
            if ordinal is _MISSING:
                raise UnknownRequestError(request_id)
            if request_id in self._cancelled:
                return SubmitOutcome.CANCELLED
            if request_id in self._seen:
                return SubmitOutcome.DUPLICATE
            self._seen.add(request_id)
            self._buffer.append((ordinal, request_id, value))
            return SubmitOutcome.ACCEPTED

    def cancel(self, request_id: RequestId) -> CancelOutcome:
        with self._lock:
            ordinal = self._index_by_id.get(request_id, _MISSING)
            if ordinal is _MISSING:
                raise UnknownRequestError(request_id)
            if request_id in self._returned:
                return CancelOutcome.ALREADY_RETURNED
            if request_id in self._cancelled:
                return CancelOutcome.ALREADY_CANCELLED
            self._cancelled.add(request_id)
            self._cancelled_ordinals.add(ordinal)
            return CancelOutcome.CANCELLED

    def take_ready(self) -> list[MergedResult[RequestId, ValueT]]:
        with self._lock:
            candidates = sorted(self._buffer, key=lambda item: item[0])
            output: list[MergedResult[RequestId, ValueT]] = []
            cursor = self._cursor

            while cursor < self._size and cursor in self._cancelled_ordinals:
                cursor += 1
            for ordinal, request_id, value in candidates:
                if ordinal < cursor:
                    continue
                if ordinal != cursor:
                    break
                cursor += 1
                while cursor < self._size and cursor in self._cancelled_ordinals:
                    cursor += 1
                if request_id in self._cancelled:
                    continue
                output.append(MergedResult(ordinal, request_id, value))
                self._returned.add(request_id)

            self._cursor = cursor
            self._buffer = [
                item for item in self._buffer if item[0] >= cursor
            ]
            return output
