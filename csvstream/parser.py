"""Incremental CSV parsing with bounded parser memory.

The public streaming functions accept text chunks.  Physical lines are split
in bulk and handed to CPython's C-backed :mod:`csv` reader, which keeps the
quote state when a record spans a chunk boundary.
"""

from __future__ import annotations

import codecs
import csv
import io
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

DEFAULT_CHUNK_SIZE = 64 * 1024
DEFAULT_ENCODING = "utf-8-sig"


def _require_chunk_size(chunk_size: int) -> int:
    if not isinstance(chunk_size, int) or isinstance(chunk_size, bool):
        raise TypeError("chunk_size must be an integer")
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero")
    return chunk_size


class _LineBuffer:
    """Split text chunks into physical lines without retaining the whole file.

    Only the trailing physical line which has not ended yet is retained.  A
    trailing ``\\r`` is also retained until the next chunk arrives so that a
    CRLF split across chunk boundaries remains one line ending.
    """

    __slots__ = ("_segments",)

    def __init__(self) -> None:
        self._segments: list[str] = []

    @property
    def pending_chars(self) -> int:
        return sum(len(segment) for segment in self._segments)

    def feed(self, chunk: str, *, final: bool = False) -> list[str]:
        if not isinstance(chunk, str):
            raise TypeError("text chunks must be str")
        if chunk:
            self._segments.append(chunk)
        if not final and not chunk:
            return []

        if not final and "\n" not in chunk and "\r" not in chunk:
            return []

        text = "".join(self._segments)
        self._segments.clear()
        if not text:
            return []

        parts = text.splitlines(keepends=True)
        lines: list[str] = []
        carry = ""
        last_index = len(parts) - 1
        for index, part in enumerate(parts):
            carry += part
            if part.endswith("\n"):
                lines.append(carry)
                carry = ""
            elif part.endswith("\r"):
                if index < last_index:
                    lines.append(carry)
                    carry = ""
            # Other line separators recognised by str.splitlines are kept
            # inside the current line; CSV only treats CR/LF as line endings.

        if carry:
            if final:
                lines.append(carry)
            else:
                self._segments.append(carry)
        return lines


def _iter_physical_lines(
    chunks: Iterable[str], buffer: _LineBuffer
) -> Iterator[str]:
    for chunk in chunks:
        yield from buffer.feed(chunk)
    yield from buffer.feed("", final=True)


def _iter_decoded_lines(
    chunks: Iterable[bytes],
    *,
    encoding: str,
    errors: str,
    buffer: _LineBuffer,
) -> Iterator[str]:
    decoder = codecs.getincrementaldecoder(encoding)(errors=errors)
    for chunk in chunks:
        if not isinstance(chunk, (bytes, bytearray, memoryview)):
            raise TypeError("byte chunks must be bytes-like")
        text = decoder.decode(chunk, final=False)
        if text:
            yield from buffer.feed(text)
    tail = decoder.decode(b"", final=True)
    if tail:
        yield from buffer.feed(tail, final=True)
    else:
        yield from buffer.feed("", final=True)


def iter_records(
    chunks: Iterable[str], **reader_kwargs: Any
) -> Iterator[list[str]]:
    """Yield CSV records from an iterable of text chunks.

    ``reader_kwargs`` are forwarded to :func:`csv.reader` (for example
    ``delimiter``, ``quotechar`` or ``strict``).  No records or chunks are
    accumulated across calls; the caller controls consumption and therefore
    keeps memory bounded when it does not materialise the result.
    """

    buffer = _LineBuffer()
    yield from csv.reader(
        _iter_physical_lines(chunks, buffer), **reader_kwargs
    )


def iter_bytes(
    chunks: Iterable[bytes],
    *,
    encoding: str = DEFAULT_ENCODING,
    errors: str = "strict",
    **reader_kwargs: Any,
) -> Iterator[list[str]]:
    """Yield CSV records from byte chunks using incremental UTF-8 decoding."""

    buffer = _LineBuffer()
    yield from csv.reader(
        _iter_decoded_lines(
            chunks, encoding=encoding, errors=errors, buffer=buffer
        ),
        **reader_kwargs,
    )


def iter_string(
    text: str,
    *,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    **reader_kwargs: Any,
) -> Iterator[list[str]]:
    """Split an in-memory string into bounded chunks and parse it lazily."""

    if not isinstance(text, str):
        raise TypeError("text must be str")
    size = _require_chunk_size(chunk_size)

    def chunks() -> Iterator[str]:
        for offset in range(0, len(text), size):
            yield text[offset : offset + size]

    return iter_records(chunks(), **reader_kwargs)


def iter_file(
    path: str | Path,
    *,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    encoding: str = DEFAULT_ENCODING,
    errors: str = "strict",
    **reader_kwargs: Any,
) -> Iterator[list[str]]:
    """Yield records while reading a file in fixed-size binary chunks."""

    size = _require_chunk_size(chunk_size)

    def chunks() -> Iterator[bytes]:
        with open(path, "rb") as handle:
            while True:
                chunk = handle.read(size)
                if not chunk:
                    return
                yield chunk

    return iter_bytes(
        chunks(), encoding=encoding, errors=errors, **reader_kwargs
    )


def parse_file(
    path: str | Path,
    *,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    encoding: str = DEFAULT_ENCODING,
    errors: str = "strict",
    **reader_kwargs: Any,
) -> list[list[str]]:
    """Parse a file and return all records.

    The streaming iterator is used internally, but materialising every result
    necessarily makes memory proportional to the number of output records.
    """

    return list(
        iter_file(
            path,
            chunk_size=chunk_size,
            encoding=encoding,
            errors=errors,
            **reader_kwargs,
        )
    )


def parse_csv(
    data: str | bytes,
    *,
    encoding: str = DEFAULT_ENCODING,
    **reader_kwargs: Any,
) -> list[list[str]]:
    """Parse a complete CSV document and return all records.

    This is the eager reference API used by the streaming consistency tests.
    """

    if isinstance(data, str):
        text = data
    elif isinstance(data, (bytes, bytearray, memoryview)):
        text = bytes(data).decode(encoding)
    else:
        raise TypeError("data must be str or bytes-like")
    return list(csv.reader(io.StringIO(text, newline=""), **reader_kwargs))


class _RecordBoundary:
    """Track just enough CSV state to locate an unquoted record ending."""

    __slots__ = (
        "delimiter",
        "quotechar",
        "escapechar",
        "doublequote",
        "skipinitialspace",
        "in_quotes",
        "field_start",
        "escaped",
    )

    def __init__(self, reader_kwargs: dict[str, Any]) -> None:
        dialect = reader_kwargs.get("dialect")
        if isinstance(dialect, str):
            dialect = csv.get_dialect(dialect)
        elif dialect is None:
            dialect = csv.excel
        self.delimiter = reader_kwargs.get(
            "delimiter", getattr(dialect, "delimiter", ",")
        )
        self.quotechar = reader_kwargs.get(
            "quotechar", getattr(dialect, "quotechar", '"')
        )
        self.escapechar = reader_kwargs.get(
            "escapechar", getattr(dialect, "escapechar", None)
        )
        self.doublequote = reader_kwargs.get(
            "doublequote", getattr(dialect, "doublequote", True)
        )
        self.skipinitialspace = reader_kwargs.get(
            "skipinitialspace",
            getattr(dialect, "skipinitialspace", False),
        )
        self.reset()

    def reset(self) -> None:
        self.in_quotes = False
        self.field_start = True
        self.escaped = False

    def scan_line(self, line: str) -> bool:
        """Return True if this physical line ends a complete record."""

        index = 0
        length = len(line)
        while index < length:
            char = line[index]
            if self.in_quotes:
                if self.escaped:
                    self.escaped = False
                    index += 1
                    continue
                if self.escapechar is not None and char == self.escapechar:
                    self.escaped = True
                    index += 1
                    continue
                if char == self.quotechar:
                    if (
                        self.doublequote
                        and index + 1 < length
                        and line[index + 1] == self.quotechar
                    ):
                        index += 2
                        continue
                    self.in_quotes = False
                index += 1
                continue

            if self.escapechar is not None and char == self.escapechar:
                index += 1
                if index < length:
                    if (
                        line[index] == "\r"
                        and index + 1 < length
                        and line[index + 1] == "\n"
                    ):
                        index += 2
                    else:
                        index += 1
                self.field_start = False
                continue
            if char == "\n" or char == "\r":
                self.reset()
                return True
            if char == self.delimiter:
                self.field_start = True
            elif char == self.quotechar and self.field_start:
                self.in_quotes = True
                self.field_start = False
            elif (
                self.skipinitialspace
                and self.field_start
                and char in " \t"
            ):
                pass
            else:
                self.field_start = False
            index += 1
        return False


class _PushRecordReader:
    __slots__ = ("_lines", "_boundary", "_reader_kwargs")

    def __init__(self, reader_kwargs: dict[str, Any]) -> None:
        self._lines: list[str] = []
        self._boundary = _RecordBoundary(reader_kwargs)
        self._reader_kwargs = reader_kwargs

    @property
    def pending_chars(self) -> int:
        return sum(len(line) for line in self._lines)

    def add_line(self, line: str) -> list[list[str]]:
        self._lines.append(line)
        if not self._boundary.scan_line(line):
            return []
        records = list(csv.reader(self._lines, **self._reader_kwargs))
        self._lines.clear()
        return records

    def finish(self) -> list[list[str]]:
        if not self._lines:
            return []
        records = list(csv.reader(self._lines, **self._reader_kwargs))
        self._lines.clear()
        self._boundary.reset()
        return records


class CSVParser:
    """Push-based incremental CSV parser.

    ``feed`` returns all records completed by that chunk.  Quote and field
    state is retained when a record continues in the next chunk.  Call
    :meth:`close` once to flush a final record which has no trailing newline.
    """

    def __init__(
        self,
        *,
        encoding: str = DEFAULT_ENCODING,
        errors: str = "strict",
        **reader_kwargs: Any,
    ) -> None:
        self._buffer = _LineBuffer()
        self._records = _PushRecordReader(reader_kwargs)
        self._decoder = codecs.getincrementaldecoder(encoding)(errors=errors)
        self._closed = False

    @property
    def pending_chars(self) -> int:
        """Characters retained in an incomplete line or record."""

        return self._buffer.pending_chars + self._records.pending_chars

    def feed(self, chunk: str) -> list[list[str]]:
        """Consume one text chunk and return newly completed records."""

        if self._closed:
            raise ValueError("cannot feed a closed parser")
        return self._consume(self._buffer.feed(chunk))

    def feed_bytes(self, chunk: bytes) -> list[list[str]]:
        """Consume one byte chunk and return newly completed records."""

        if self._closed:
            raise ValueError("cannot feed a closed parser")
        if not isinstance(chunk, (bytes, bytearray, memoryview)):
            raise TypeError("byte chunks must be bytes-like")
        text = self._decoder.decode(chunk, final=False)
        if not text:
            return []
        return self._consume(self._buffer.feed(text))

    def close(self) -> list[list[str]]:
        """Flush buffered input and return the remaining records."""

        if self._closed:
            return []
        self._closed = True
        tail = self._decoder.decode(b"", final=True)
        records = self._consume(self._buffer.feed(tail, final=True))
        records.extend(self._records.finish())
        return records

    def _consume(self, lines: Iterable[str]) -> list[list[str]]:
        records: list[list[str]] = []
        for line in lines:
            records.extend(self._records.add_line(line))
        return records


StreamingCSVParser = CSVParser
