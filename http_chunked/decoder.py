"""Incremental HTTP/1.1 chunked transfer coding decoder (RFC 9112).

The decoder is a push-style state machine: arbitrary byte chunks, split at any
boundary, can be fed through :meth:`ChunkedDecoder.feed`.  Parser state only
retains the unfinished line or partial chunk data observed at the chunk tail,
so peak parser memory stays bounded independently of the total stream size.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from os import PathLike
from typing import BinaryIO

CR = 0x0D
LF = 0x0A
SEMI = 0x3B
COLON = 0x3A
SPACE = 0x20
TAB = 0x09

_HEX_DIGITS = {
    **{ord("0") + index: index for index in range(10)},
    **{ord("a") + index: 10 + index for index in range(6)},
    **{ord("A") + index: 10 + index for index in range(6)},
}

# Internal parser states.
_CHUNK_START = 0
_CHUNK_DATA = 1
_TRAILERS = 2
_DONE = 3
_FAILED = 4

DEFAULT_READ_SIZE = 8 * 1024
DEFAULT_MAX_LINE_SIZE = 16 * 1024
DEFAULT_MAX_TRAILER_SIZE = 64 * 1024


class ChunkedDecodeError(ValueError):
    """Base class for malformed chunked transfer codings."""


class InvalidChunkSize(ChunkedDecodeError):
    """The chunk-size line is missing, non-hex or otherwise malformed."""


class InvalidLineEnding(ChunkedDecodeError):
    """A bare CR/LF appears where RFC 9112 requires CRLF."""


class LineTooLong(ChunkedDecodeError):
    """A chunk-size line or trailer field exceeds the configured limit."""


class InvalidTrailer(ChunkedDecodeError):
    """A trailer section contains a malformed field line."""


class TruncatedStream(ChunkedDecodeError):
    """The input ended while more transfer-coded bytes were expected."""


class ChunkedDecoder:
    """Push decoder for HTTP/1.1 chunked transfer coding.

    Feed arbitrary byte slices with :meth:`feed`; each call returns the
    decoded payload bytes that became available.  Chunk metadata, chunk
    extensions and trailer fields are consumed internally and exposed through
    :attr:`trailers` once the terminating chunk is reached.

    The parser retains only the unfinished tail of the most recent feed, so
    its working memory is bounded by ``max_line_size`` and the size of the
    largest feed rather than by the total stream length.
    """

    __slots__ = (
        "_buffer",
        "_pos",
        "_state",
        "_remaining",
        "_trailers",
        "_trailer_bytes",
        "_max_line_size",
        "_max_trailer_size",
        "_truncated",
        "chunk_count",
        "extension_count",
    )

    def __init__(
        self,
        *,
        max_line_size: int = DEFAULT_MAX_LINE_SIZE,
        max_trailer_size: int = DEFAULT_MAX_TRAILER_SIZE,
    ) -> None:
        if not isinstance(max_line_size, int) or isinstance(max_line_size, bool):
            raise TypeError("max_line_size must be an integer")
        if not isinstance(max_trailer_size, int) or isinstance(
            max_trailer_size, bool
        ):
            raise TypeError("max_trailer_size must be an integer")
        if max_line_size <= 0:
            raise ValueError("max_line_size must be positive")
        if max_trailer_size <= 0:
            raise ValueError("max_trailer_size must be positive")
        self._buffer = bytearray()
        self._pos = 0
        self._state = _CHUNK_START
        self._remaining = 0
        self._trailers: list[tuple[bytes, bytes]] = []
        self._trailer_bytes = 0
        self._max_line_size = max_line_size
        self._max_trailer_size = max_trailer_size
        self._truncated = False
        self.chunk_count = 0
        self.extension_count = 0

    @property
    def trailers(self) -> list[tuple[bytes, bytes]]:
        """Trailer fields collected as ``(name, value)`` byte pairs."""
        return list(self._trailers)

    @property
    def complete(self) -> bool:
        """Whether the last chunk and the trailer section were consumed."""
        return self._state == _DONE

    @property
    def failed(self) -> bool:
        """Whether parsing failed; a failed decoder never recovers."""
        return self._state == _FAILED

    @property
    def pending_bytes(self) -> int:
        """Bytes retained while waiting for a future feed."""
        return len(self._buffer) - self._pos

    def feed(self, data: bytes | bytearray | memoryview) -> bytes:
        if self._state == _FAILED:
            raise ChunkedDecodeError("decoder is in a failed state")
        if self._state == _DONE:
            if data:
                raise ChunkedDecodeError("data received after chunked stream ended")
            return b""
        if not isinstance(data, (bytes, bytearray, memoryview)):
            raise TypeError("data must be bytes-like")

        view = memoryview(data)
        if self._pos:
            del self._buffer[: self._pos]
            self._pos = 0
        if view:
            self._buffer.extend(view)

        output = bytearray()
        try:
            self._run(output)
        except ChunkedDecodeError:
            self._state = _FAILED
            raise
        if self._pos:
            if self._pos == len(self._buffer):
                self._buffer.clear()
            else:
                del self._buffer[: self._pos]
        self._pos = 0
        return bytes(output)

    def finish(self) -> bytes:
        """Assert the stream terminated cleanly and flush remaining output."""
        if self._state == _FAILED:
            raise ChunkedDecodeError("decoder is in a failed state")
        if self._truncated or self._state != _DONE:
            self._state = _FAILED
            raise TruncatedStream("chunked stream ended before the last chunk")
        if self.pending_bytes:
            raise ChunkedDecodeError("trailing bytes retained after stream end")
        return b""

    # ---- state machine -------------------------------------------------

    def _run(self, output: bytearray) -> None:
        while True:
            state = self._state
            if state == _CHUNK_START:
                if not self._consume_size_line():
                    return
            elif state == _CHUNK_DATA:
                if not self._consume_data(output):
                    return
            elif state == _TRAILERS:
                if not self._consume_trailers():
                    return
            else:
                return

    def _find_line_end(self, limit: int) -> int:
        """Return index of LF for a complete CRLF line, or ``-1`` if pending.

        A bare LF (not preceded by CR) is rejected immediately.  A trailing CR
        without its LF must wait for the next feed, since a CRLF pair may be
        split across the boundary.
        """
        buffer = self._buffer
        start = self._pos
        index = buffer.find(b"\n", start, limit)
        if index == -1:
            if buffer[limit - 1] == CR:
                pending = limit - start - 1
            else:
                pending = limit - start
            if pending > self._max_line_size:
                raise LineTooLong("line exceeds max_line_size")
            return -1
        if index == start or buffer[index - 1] != CR:
            raise InvalidLineEnding("line endings must be CRLF")
        return index

    def _consume_size_line(self) -> bool:
        buffer = self._buffer
        limit = len(buffer)
        if limit == self._pos:
            return False
        line_end = self._find_line_end(limit)
        if line_end == -1:
            return False

        line_start = self._pos
        if line_end - 1 - line_start > self._max_line_size:
            raise LineTooLong("chunk-size line exceeds max_line_size")
        semi = buffer.find(b";", line_start, line_end)
        if semi == -1:
            size_end = line_end - 1
        else:
            size_end = semi
            self.extension_count += 1

        size = 0
        if size_end == line_start:
            raise InvalidChunkSize("missing chunk-size")
        for index in range(line_start, size_end):
            digit = _HEX_DIGITS.get(buffer[index])
            if digit is None:
                raise InvalidChunkSize("chunk-size contains non-hex bytes")
            size = (size << 4) | digit
            if size > 0xFFFFFFFFFFFFFFFF:
                raise InvalidChunkSize("chunk-size exceeds 64-bit range")

        self._pos = line_end + 1
        if size == 0:
            self._state = _TRAILERS
        else:
            self._remaining = size
            self.chunk_count += 1
            self._state = _CHUNK_DATA
        return True

    def _consume_data(self, output: bytearray) -> bool:
        buffer = self._buffer
        available = len(buffer) - self._pos
        if available == 0:
            return False
        if self._remaining == 0:
            # Payload already emitted; validate the deferred frame marker.
            if available < 2:
                return False
            if buffer[self._pos] != CR or buffer[self._pos + 1] != LF:
                self._truncated = True
                return False
            self._pos += 2
            self._state = _CHUNK_START
            return True
        marker = self._pos + self._remaining
        if (
            self._remaining > 0
            and available >= self._remaining + 2
            and buffer[marker] == CR
            and buffer[marker + 1] == LF
        ):
            # Full payload plus its CRLF frame marker is available.
            output.extend(memoryview(buffer)[self._pos : marker])
            self._pos = marker + 2
            self._remaining = 0
            self._state = _CHUNK_START
            return True

        # The chunk is not fully framed in this feed.  Emit the bytes that
        # are provably payload, holding back a trailing CR: it might be the
        # CR of a frame marker whose LF arrives in the next feed.  Whether a
        # held-back stream is truncated is decided by finish().
        take = min(available, self._remaining)
        if take and buffer[self._pos + take - 1] == CR:
            take -= 1
        if take <= 0:
            return False
        output.extend(memoryview(buffer)[self._pos : self._pos + take])
        self._pos += take
        self._remaining -= take
        return False

    def _consume_trailers(self) -> bool:
        buffer = self._buffer
        limit = len(buffer)
        while limit - self._pos:
            line_end = self._find_line_end(limit)
            if line_end == -1:
                return False
            line_start = self._pos
            line_length = line_end - 1 - line_start
            self._trailer_bytes += line_length
            if self._trailer_bytes > self._max_trailer_size:
                raise LineTooLong("trailer section exceeds max_trailer_size")
            self._pos = line_end + 1

            if line_length == 0:
                self._state = _DONE
                return True
            self._parse_trailer_line(line_start, line_end - 1)
        return False

    def _parse_trailer_line(self, start: int, end: int) -> None:
        buffer = self._buffer
        colon = buffer.find(b":", start, end)
        if colon <= start:
            raise InvalidTrailer("trailer field must start with a name and ':'")
        name = bytes(buffer[start:colon])
        value_start = colon + 1
        while value_start < end and buffer[value_start] in (SPACE, TAB):
            value_start += 1
        value_end = end
        while value_end > value_start and buffer[value_end - 1] in (SPACE, TAB):
            value_end -= 1
        self._trailers.append((name, bytes(buffer[value_start:value_end])))


def decode(
    data: bytes | bytearray | memoryview,
    *,
    max_line_size: int = DEFAULT_MAX_LINE_SIZE,
    max_trailer_size: int = DEFAULT_MAX_TRAILER_SIZE,
) -> tuple[bytes, list[tuple[bytes, bytes]]]:
    """Decode a complete chunked byte string in one call.

    Returns the reassembled payload and the trailer fields.  The parser itself
    never buffers the whole payload; the returned payload is materialised
    because the caller asked for a single ``bytes`` object.
    """
    decoder = ChunkedDecoder(
        max_line_size=max_line_size,
        max_trailer_size=max_trailer_size,
    )
    payload = decoder.feed(data)
    decoder.finish()
    return payload, decoder.trailers


def iter_chunks(
    chunks: Iterable[bytes | bytearray | memoryview],
    *,
    max_line_size: int = DEFAULT_MAX_LINE_SIZE,
    max_trailer_size: int = DEFAULT_MAX_TRAILER_SIZE,
) -> Iterator[bytes]:
    """Yield decoded payload pieces from an iterable of wire chunks."""
    decoder = ChunkedDecoder(
        max_line_size=max_line_size,
        max_trailer_size=max_trailer_size,
    )
    for chunk in chunks:
        output = decoder.feed(chunk)
        if output:
            yield output
    decoder.finish()


def iter_file(
    file: str | PathLike[str] | BinaryIO,
    *,
    read_size: int = DEFAULT_READ_SIZE,
    max_line_size: int = DEFAULT_MAX_LINE_SIZE,
    max_trailer_size: int = DEFAULT_MAX_TRAILER_SIZE,
) -> Iterator[bytes]:
    """Stream a chunked body from a path or an open binary file object."""
    if not isinstance(read_size, int) or isinstance(read_size, bool):
        raise TypeError("read_size must be an integer")
    if read_size <= 0:
        raise ValueError("read_size must be positive")

    decoder = ChunkedDecoder(
        max_line_size=max_line_size,
        max_trailer_size=max_trailer_size,
    )
    if isinstance(file, (str, PathLike)):
        with open(file, "rb") as handle:
            yield from _drain_file(handle, read_size, decoder)
    else:
        yield from _drain_file(file, read_size, decoder)


def _drain_file(
    handle: BinaryIO, read_size: int, decoder: ChunkedDecoder
) -> Iterator[bytes]:
    while True:
        wire = handle.read(read_size)
        if not wire:
            break
        output = decoder.feed(wire)
        if output:
            yield output
    decoder.finish()
