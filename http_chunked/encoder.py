"""Helpers that emit HTTP/1.1 chunked transfer coding on the wire.

These are primarily useful for tests and benchmarks; production callers
normally receive chunked data from a socket rather than producing it.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator


def encode_chunk(
    data: bytes | bytearray | memoryview,
    extensions: Iterable[bytes] = (),
) -> bytes:
    """Return one wire chunk, including its size line and trailing CRLF."""
    line = format(len(data), "x").encode("ascii")
    for extension in extensions:
        line += b";" + bytes(extension)
    return line + b"\r\n" + bytes(data) + b"\r\n"


def encode(
    payload: bytes | bytearray | memoryview,
    chunk_size: int,
    *,
    trailers: Iterable[tuple[bytes, bytes]] = (),
) -> bytes:
    """Encode ``payload`` using fixed-size chunks and optional trailers."""
    if not isinstance(chunk_size, int) or isinstance(chunk_size, bool):
        raise TypeError("chunk_size must be an integer")
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    parts = [
        encode_chunk(payload[offset : offset + chunk_size])
        for offset in range(0, len(payload), chunk_size)
    ]
    parts.append(b"0\r\n")
    for name, value in trailers:
        parts.append(name + b": " + value + b"\r\n")
    parts.append(b"\r\n")
    return b"".join(parts)


def iter_wire(
    payload: bytes | bytearray | memoryview, chunk_size: int
) -> Iterator[bytes]:
    """Yield wire chunks without materialising the whole encoded stream."""
    if not isinstance(chunk_size, int) or isinstance(chunk_size, bool):
        raise TypeError("chunk_size must be an integer")
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    for offset in range(0, len(payload), chunk_size):
        yield encode_chunk(payload[offset : offset + chunk_size])
    yield b"0\r\n\r\n"
