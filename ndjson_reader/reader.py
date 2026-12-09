"""Bounded-memory streaming reader for newline-delimited JSON."""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator
from typing import Any, Optional, Union

from .errors import (
    NDJSONDecodeError,
    NDJSONLineTooLongError,
    NDJSONParseError,
    NDJSONStateError,
)

BytesLike = Union[bytes, bytearray, memoryview]

_BOM = b"\xef\xbb\xbf"
_SKIP = object()


def _normalize_chunk(data: BytesLike) -> Union[bytes, bytearray]:
    if isinstance(data, str):
        raise TypeError("NDJSON input chunks must be bytes, not str")
    if isinstance(data, (bytes, bytearray)):
        return data
    if isinstance(data, memoryview):
        return data.tobytes()
    raise TypeError(f"unsupported NDJSON chunk type: {type(data).__name__}")


class NDJSONReader:
    """Incrementally split, decode, and parse NDJSON input.

    Only the current incomplete line is retained. Completed records are yielded
    immediately, so memory usage is bounded by the largest line (plus one input
    chunk), not by the number of records already processed.
    """

    def __init__(
        self,
        *,
        parse_json: bool = True,
        skip_blank_lines: bool = False,
        max_line_bytes: Optional[int] = None,
        allow_bom: bool = True,
    ) -> None:
        if max_line_bytes is not None and max_line_bytes < 1:
            raise ValueError("max_line_bytes must be positive or None")
        self._parse_json = parse_json
        self._skip_blank_lines = skip_blank_lines
        self._max_line_bytes = max_line_bytes
        self._allow_bom = allow_bom

        self._buffer = bytearray()
        self._pending_start = 0
        self._input_offset = 0
        self._line_number = 0
        self._records_emitted = 0
        self._first_line = True
        self._finished = False
        self._failed = False

    @property
    def line_number(self) -> int:
        """Number of physical lines consumed so far."""
        return self._line_number

    @property
    def records_emitted(self) -> int:
        """Number of successfully parsed records yielded so far."""
        return self._records_emitted

    @property
    def byte_offset(self) -> int:
        """Absolute byte offset at the end of all accepted chunks."""
        return self._input_offset

    @property
    def finished(self) -> bool:
        return self._finished

    @property
    def failed(self) -> bool:
        return self._failed

    def feed(self, data: BytesLike) -> list[Any]:
        """Consume one input chunk and return all records it completed."""
        self._require_accepting()
        return list(self._consume(data))

    def iter_feed(self, data: BytesLike) -> Iterator[Any]:
        """Consume one input chunk, yielding completed records lazily."""
        self._require_accepting()
        return self._consume(data)

    def finish(self) -> list[Any]:
        """Flush the final line when the stream has no trailing newline."""
        if self._finished:
            return []
        if self._failed:
            raise NDJSONStateError("reader cannot finish after a previous error")
        records = list(self._finish())
        return records

    def iter_chunks(self, chunks: Iterable[BytesLike]) -> Iterator[Any]:
        """Yield records from an iterable of byte chunks in input order."""
        for chunk in chunks:
            yield from self.iter_feed(chunk)
        yield from self._finish()

    def read(self, source: Any, *, chunk_size: int = 64 * 1024) -> Iterator[Any]:
        """Yield records from a binary object exposing ``read(size)``."""
        if chunk_size < 1:
            raise ValueError("chunk_size must be positive")
        while True:
            chunk = source.read(chunk_size)
            if not chunk:
                break
            yield from self.iter_feed(chunk)
        yield from self._finish()

    def _require_accepting(self) -> None:
        if self._failed:
            raise NDJSONStateError("reader cannot continue after a previous error")
        if self._finished:
            raise NDJSONStateError("reader is already finished")

    def _consume(self, data: BytesLike) -> Iterator[Any]:
        raw = _normalize_chunk(data)
        length = len(raw)
        if length == 0:
            return
        chunk_start = self._input_offset
        self._input_offset += length
        try:
            yield from self._split(raw, chunk_start)
        except BaseException:
            self._failed = True
            raise

    def _finish(self) -> Iterator[Any]:
        try:
            if self._buffer:
                raw = bytes(self._buffer)
                offset = self._pending_start
                self._buffer.clear()
                record = self._emit_line(raw, offset)
                if record is not _SKIP:
                    yield record
            self._finished = True
        except BaseException:
            self._failed = True
            raise

    def _split(
        self, raw: Union[bytes, bytearray], chunk_start: int
    ) -> Iterator[Any]:
        pos = 0
        if self._buffer:
            newline = raw.find(b"\n")
            if newline < 0:
                self._append_pending(raw)
                return
            self._append_pending(raw[:newline])
            record = self._emit_line(
                bytes(self._buffer), self._pending_start
            )
            self._buffer.clear()
            if record is not _SKIP:
                yield record
            pos = newline + 1

        while pos < len(raw):
            newline = raw.find(b"\n", pos)
            line_start = chunk_start + pos
            if newline < 0:
                self._pending_start = line_start
                self._append_pending(raw[pos:])
                return

            line_length = newline - pos
            self._check_line_length(line_length, line_start)
            record = self._emit_line(raw[pos:newline], line_start)
            if record is not _SKIP:
                yield record
            pos = newline + 1

    def _append_pending(self, segment: Union[bytes, bytearray]) -> None:
        if not segment:
            return
        if not self._buffer:
            self._pending_start = self._input_offset - len(segment)
        new_length = len(self._buffer) + len(segment)
        if self._max_line_bytes is not None and new_length > self._max_line_bytes:
            self._raise_too_long(self._pending_start)
        self._buffer.extend(segment)

    def _check_line_length(self, length: int, line_start: int) -> None:
        if self._max_line_bytes is not None and length > self._max_line_bytes:
            self._raise_too_long(line_start)

    def _raise_too_long(self, line_start: int) -> None:
        raise NDJSONLineTooLongError(
            f"line exceeds max_line_bytes={self._max_line_bytes}",
            line_number=self._line_number + 1,
            record_number=self._records_emitted + 1,
            byte_offset=line_start + self._max_line_bytes,
        )

    def _emit_line(
        self, raw: Union[bytes, bytearray], line_start: int
    ) -> Any:
        self._line_number += 1
        content = raw
        if content.endswith(b"\r"):
            content = content[:-1]

        if self._first_line:
            self._first_line = False
            if self._allow_bom and content.startswith(_BOM):
                content = content[len(_BOM) :]
                line_start += len(_BOM)

        try:
            text = str(content, "utf-8")
        except UnicodeDecodeError as exc:
            prefix = bytes(content[: exc.start]).decode("utf-8")
            raise NDJSONDecodeError(
                f"invalid UTF-8 at byte {line_start + exc.start}: {exc.reason}",
                line_number=self._line_number,
                record_number=self._records_emitted + 1,
                byte_offset=line_start + exc.start,
                column=len(prefix) + 1,
            ) from exc

        if self._skip_blank_lines and not text.strip():
            return _SKIP
        if not self._parse_json:
            self._records_emitted += 1
            return text
        return self._parse(text, line_start)

    def _parse(self, text: str, line_start: int) -> Any:
        try:
            record = json.loads(text, parse_constant=_reject_constant)
        except json.JSONDecodeError as exc:
            byte_offset = line_start + _utf8_length(text, exc.pos)
            raise NDJSONParseError(
                f"invalid JSON: {exc.msg}",
                line_number=self._line_number,
                record_number=self._records_emitted + 1,
                byte_offset=byte_offset,
                column=exc.colno,
            ) from exc
        except _NonFiniteConstant as exc:
            char_pos = _find_outside_string(text, exc.value)
            byte_offset = line_start + _utf8_length(text, char_pos)
            raise NDJSONParseError(
                f"non-standard JSON constant {exc.value!r} is not allowed",
                line_number=self._line_number,
                record_number=self._records_emitted + 1,
                byte_offset=byte_offset,
                column=char_pos + 1,
            ) from None

        self._records_emitted += 1
        return record


class _NonFiniteConstant(ValueError):
    def __init__(self, value: str) -> None:
        self.value = value


def _reject_constant(value: str) -> Any:
    raise _NonFiniteConstant(value)


def _utf8_length(text: str, end: int) -> int:
    return len(text[:end].encode("utf-8"))


def _find_outside_string(text: str, token: str) -> int:
    in_string = False
    escaped = False
    index = 0
    while index < len(text):
        char = text[index]
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            index += 1
            continue
        if char == '"':
            in_string = True
            index += 1
            continue
        if text.startswith(token, index):
            return index
        index += 1
    return max(len(text) - len(token), 0)


def iter_records(chunks: Iterable[BytesLike], **kwargs: Any) -> Iterator[Any]:
    """Convenience wrapper around :meth:`NDJSONReader.iter_chunks`."""
    return NDJSONReader(**kwargs).iter_chunks(chunks)


def read_records(source: Any, **kwargs: Any) -> Iterator[Any]:
    """Convenience wrapper around :meth:`NDJSONReader.read`."""
    return NDJSONReader(**kwargs).read(source)
