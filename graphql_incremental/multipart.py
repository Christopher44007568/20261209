"""Incremental parser for the ``multipart/mixed`` GraphQL transport.

The decoder retains only the unfinished multipart header/body tail.  Completed
parts are returned immediately and never cached by the decoder, so memory is
bounded by the largest individual part rather than the whole response.
"""

from __future__ import annotations

from dataclasses import dataclass
from email.message import Message
from typing import Iterable, Iterator

from .errors import (
    HeaderTooLarge,
    InvalidBoundary,
    InvalidHeader,
    MissingBoundary,
    MultipartError,
    PartTooLarge,
    TruncatedMultipart,
)

DEFAULT_MAX_HEADER_BYTES = 64 * 1024
DEFAULT_MAX_PART_BYTES = 64 * 1024 * 1024

_PREAMBLE = 0
_AFTER_BOUNDARY = 1
_HEADERS = 2
_BODY = 3
_DONE = 4
_FAILED = 5


@dataclass(frozen=True, slots=True)
class MultipartPart:
    """One completed multipart part."""

    headers: dict[str, str]
    body: bytes


def boundary_from_content_type(content_type: str) -> bytes:
    """Extract a boundary from a multipart Content-Type value."""
    if not isinstance(content_type, str):
        raise TypeError("content_type must be a string")
    message = Message()
    message["content-type"] = content_type
    media_type = message.get_content_type()
    if not media_type.startswith("multipart/"):
        raise MissingBoundary(f"not a multipart Content-Type: {media_type!r}")
    boundary = message.get_param("boundary")
    if not boundary:
        raise MissingBoundary("multipart Content-Type has no boundary parameter")
    encoded = boundary.encode("latin-1")
    if not encoded or len(encoded) > 70 or b"\r" in encoded or b"\n" in encoded:
        raise InvalidBoundary("invalid multipart boundary")
    return encoded


class MultipartDecoder:
    """Push parser for ``multipart/mixed`` response bodies.

    ``feed()`` accepts arbitrary byte slices and returns parts completed by the
    call.  The caller should consume those parts immediately; the decoder does
    not retain them afterwards.
    """

    __slots__ = (
        "_boundary",
        "_delimiter",
        "_buffer",
        "_state",
        "_headers",
        "_max_header_bytes",
        "_max_part_bytes",
        "_failed",
        "_closed",
        "_epilogue_bytes",
        "part_count",
    )

    def __init__(
        self,
        boundary: bytes | str | None = None,
        *,
        content_type: str | None = None,
        max_header_bytes: int = DEFAULT_MAX_HEADER_BYTES,
        max_part_bytes: int = DEFAULT_MAX_PART_BYTES,
    ) -> None:
        if boundary is None:
            if content_type is None:
                raise MissingBoundary(
                    "provide boundary= or content_type= for multipart decoding"
                )
            boundary_bytes = boundary_from_content_type(content_type)
        elif isinstance(boundary, str):
            boundary_bytes = boundary.encode("latin-1")
        elif isinstance(boundary, bytes):
            boundary_bytes = boundary
        else:
            raise TypeError("boundary must be bytes, str, or None")
        boundary_bytes = boundary_bytes.strip()
        if boundary_bytes.startswith(b"--"):
            boundary_bytes = boundary_bytes[2:]
        if not boundary_bytes or len(boundary_bytes) > 70:
            raise InvalidBoundary("boundary must contain 1 to 70 bytes")
        if b"\r" in boundary_bytes or b"\n" in boundary_bytes:
            raise InvalidBoundary("boundary cannot contain CR or LF")
        if not isinstance(max_header_bytes, int) or isinstance(
            max_header_bytes, bool
        ):
            raise TypeError("max_header_bytes must be an integer")
        if not isinstance(max_part_bytes, int) or isinstance(
            max_part_bytes, bool
        ):
            raise TypeError("max_part_bytes must be an integer")
        if max_header_bytes <= 0 or max_part_bytes <= 0:
            raise ValueError("multipart size limits must be positive")

        self._boundary = boundary_bytes
        self._delimiter = b"--" + boundary_bytes
        self._buffer = bytearray()
        self._state = _PREAMBLE
        self._headers: dict[str, str] = {}
        self._max_header_bytes = max_header_bytes
        self._max_part_bytes = max_part_bytes
        self._failed = False
        self._closed = False
        self._epilogue_bytes = 0
        self.part_count = 0

    @property
    def boundary(self) -> bytes:
        return self._boundary

    @property
    def closed(self) -> bool:
        """Whether the closing ``--boundary--`` delimiter was consumed."""
        return self._closed

    @property
    def failed(self) -> bool:
        return self._failed

    @property
    def pending_bytes(self) -> int:
        """Unfinished bytes retained for the next feed."""
        return len(self._buffer)

    def feed(self, data: bytes | bytearray | memoryview) -> list[MultipartPart]:
        """Consume bytes and return parts completed by this call."""
        if self._failed:
            raise MultipartError("multipart decoder is in a failed state")
        if not isinstance(data, (bytes, bytearray, memoryview)):
            raise TypeError("multipart input chunks must be bytes-like")
        if self._closed:
            self._epilogue_bytes += len(data)
            return []
        if data:
            self._buffer.extend(data)

        parts: list[MultipartPart] = []
        try:
            while True:
                if self._state == _PREAMBLE:
                    if not self._consume_preamble():
                        break
                elif self._state == _AFTER_BOUNDARY:
                    if not self._consume_boundary_suffix():
                        break
                elif self._state == _HEADERS:
                    if not self._consume_headers():
                        break
                elif self._state == _BODY:
                    part = self._consume_body()
                    if part is None:
                        break
                    parts.append(part)
                else:
                    break
        except MultipartError:
            self._failed = True
            self._buffer.clear()
            raise
        return parts

    def finish(self) -> list[MultipartPart]:
        """Assert that the closing boundary arrived and flush the tail."""
        if self._failed:
            raise MultipartError("multipart decoder is in a failed state")
        parts = self.feed(b"")
        if not self._closed:
            self._failed = True
            raise TruncatedMultipart(
                "multipart stream ended before closing boundary"
            )
        return parts

    def _consume_preamble(self) -> bool:
        delimiter = self._delimiter
        index = self._buffer.find(delimiter)
        while index != -1:
            if index > 0 and self._buffer[index - 1] != 0x0A:
                index = self._buffer.find(delimiter, index + 1)
                continue
            if not self._valid_boundary_suffix(index + len(delimiter)):
                index = self._buffer.find(delimiter, index + 1)
                continue
            break
        if index == -1:
            keep = len(delimiter) + 1
            if len(self._buffer) > keep:
                del self._buffer[:-keep]
            return False
        del self._buffer[: index + len(delimiter)]
        self._state = _AFTER_BOUNDARY
        self._headers = {}
        return self._consume_boundary_suffix()

    def _consume_boundary_suffix(self) -> bool:
        buffer = self._buffer
        pos = 0
        while pos < len(buffer) and buffer[pos] in (0x20, 0x09):
            pos += 1
        if pos == len(buffer):
            del buffer[:pos]
            return False
        if buffer[pos : pos + 2] == b"--":
            self._closed = True
            self._state = _DONE
            del buffer[: pos + 2]
            self._consume_line_end()
            self._epilogue_bytes += len(buffer)
            buffer.clear()
            return False
        newline = self._line_end(buffer, pos)
        if newline is None:
            del buffer[:pos]
            return False
        if newline == -1:
            raise InvalidBoundary("boundary delimiter must end with CRLF or LF")
        del buffer[: newline + 1]
        self._state = _HEADERS
        return True

    @staticmethod
    def _line_end(buffer: bytearray, start: int = 0) -> int | None:
        """Return LF index, -1 for invalid CR not followed by LF, or None."""
        newline = buffer.find(b"\n", start)
        if newline == -1:
            return None
        if newline > start and buffer[newline - 1] == 0x0D:
            return newline
        if newline == start:
            return newline
        return -1

    def _consume_line_end(self) -> None:
        buffer = self._buffer
        if buffer.startswith(b"\r\n"):
            del buffer[:2]
        elif buffer.startswith(b"\n"):
            del buffer[:1]

    def _consume_headers(self) -> bool:
        buffer = self._buffer
        if buffer.startswith(b"\r\n"):
            del buffer[:2]
            self._headers = {}
            self._state = _BODY
            return True
        if buffer.startswith(b"\n"):
            del buffer[:1]
            self._headers = {}
            self._state = _BODY
            return True

        crlf_end = buffer.find(b"\r\n\r\n")
        lf_end = buffer.find(b"\n\n")
        candidates = [
            (end + 4, end, b"\r\n")
            for end in (crlf_end,)
            if end != -1
        ]
        if lf_end != -1 and (crlf_end == -1 or lf_end < crlf_end):
            candidates.append((lf_end + 2, lf_end, b"\n"))
        if not candidates:
            if len(buffer) > self._max_header_bytes:
                raise HeaderTooLarge(
                    f"part headers exceed {self._max_header_bytes} bytes"
                )
            return False

        consumed, end, separator = min(candidates)
        raw_headers = bytes(buffer[:end])
        del buffer[:consumed]
        self._headers = self._parse_headers(raw_headers, separator)
        self._state = _BODY
        return True

    @staticmethod
    def _parse_headers(raw: bytes, separator: bytes) -> dict[str, str]:
        lines = raw.split(separator)
        headers: dict[str, str] = {}
        current_name: str | None = None
        current_value = ""
        for line in lines:
            if line[:1] in (b" ", b"\t"):
                if current_name is None:
                    raise InvalidHeader("header continuation without a field")
                current_value += " " + line.strip().decode("latin-1")
                continue
            if current_name is not None:
                headers[current_name] = current_value
            name, colon, value = line.partition(b":")
            if not colon:
                raise InvalidHeader(f"header line missing colon: {line!r}")
            name_text = name.strip().decode("latin-1").lower()
            if not name_text or any(ch in name_text for ch in " \t"):
                raise InvalidHeader(f"invalid header name: {name!r}")
            current_name = name_text
            current_value = value.strip().decode("latin-1")
        if current_name is not None:
            headers[current_name] = current_value
        return headers

    def _consume_body(self) -> MultipartPart | None:
        buffer = self._buffer
        delimiter = self._delimiter
        crlf_marker = b"\r\n" + delimiter
        lf_marker = b"\n" + delimiter
        crlf_index = self._find_body_marker(buffer, crlf_marker, 0)
        lf_index = self._find_body_marker(buffer, lf_marker, 0)
        candidates: list[tuple[int, int]] = []
        if crlf_index != -1:
            candidates.append((crlf_index, len(crlf_marker)))
        if lf_index != -1 and (
            crlf_index == -1 or lf_index + 1 != crlf_index
        ):
            candidates.append((lf_index, len(lf_marker)))
        if not candidates:
            if len(buffer) > self._max_part_bytes:
                raise PartTooLarge(
                    f"part body exceeds {self._max_part_bytes} bytes"
                )
            return None

        index, marker_length = min(candidates)
        if index > self._max_part_bytes:
            raise PartTooLarge(f"part body exceeds {self._max_part_bytes} bytes")
        body = bytes(buffer[:index])
        del buffer[: index + marker_length]
        headers = self._headers
        self._headers = {}
        self._state = _AFTER_BOUNDARY
        self._consume_boundary_suffix()
        self.part_count += 1
        return MultipartPart(headers=headers, body=body)

    def _find_body_marker(
        self, buffer: bytearray, marker: bytes, start: int
    ) -> int:
        index = buffer.find(marker, start)
        while index != -1:
            suffix_start = index + len(marker)
            if self._valid_boundary_suffix(suffix_start):
                return index
            index = buffer.find(marker, index + 1)
        return -1

    def _valid_boundary_suffix(self, position: int) -> bool:
        buffer = self._buffer
        if position >= len(buffer):
            return False
        byte = buffer[position]
        if byte in (0x20, 0x09, 0x0A):
            return True
        if byte == 0x0D:
            return (
                position + 1 < len(buffer)
                and buffer[position + 1] == 0x0A
            )
        return buffer[position : position + 2] == b"--"


def iter_parts(
    chunks: Iterable[bytes | bytearray | memoryview],
    *,
    boundary: bytes | str | None = None,
    content_type: str | None = None,
) -> Iterator[MultipartPart]:
    """Yield decoded parts from an iterable of arbitrary byte slices."""
    decoder = MultipartDecoder(boundary=boundary, content_type=content_type)
    for chunk in chunks:
        yield from decoder.feed(chunk)
    yield from decoder.finish()
