"""Streaming archive writer.

Physical layout of an archive::

    [data packets of entry 0][manifest packet(s) of entry 0]
    [data packets of entry 1][manifest packet(s) of entry 1]
    ...
    [terminal header packet]

File payloads are read in bounded chunks and emitted immediately; nothing
buffers an entire file.  At most one partially filled manifest packet and
one data-sized chunk are held at any time, so peak memory is independent of
the total archive size.
"""

from __future__ import annotations

import zlib
from collections.abc import Iterable
from typing import BinaryIO

from . import format as fmt
from .errors import ArcFormatError, ArcNameError, ArcStateError


class ArchiveWriter:
    """Encode an arcstream archive into a binary stream or write callback."""

    def __init__(
        self,
        sink: BinaryIO | "callable",
        *,
        flags: int = 0,
        chunk_size: int = 32 * 1024,
    ) -> None:
        data_capacity = fmt.PAYLOAD_CAPACITY - fmt.DATA_FIXED_SIZE
        if not 0 < chunk_size <= data_capacity:
            raise ArcFormatError("invalid chunk size")
        self._write = sink.write if hasattr(sink, "write") else sink
        self._flags = flags
        self._chunk_size = chunk_size
        self._packet_count = 0
        self._entry_count = 0
        self._zero_fragment_count = 0
        self._manifest_size = 0
        self._manifest_buffer = bytearray()
        self._closed = False

    def _emit(self, packet_type: int, payload: bytes) -> None:
        self._write(fmt.encode_packet(packet_type, payload))
        self._packet_count += 1

    def _buffer_manifest(self, record: bytes) -> None:
        self._manifest_buffer.extend(record)
        self._manifest_size += len(record)
        capacity = fmt.PAYLOAD_CAPACITY
        while len(self._manifest_buffer) >= capacity:
            part = bytes(self._manifest_buffer[:capacity])
            del self._manifest_buffer[:capacity]
            self._emit(fmt.TYPE_MANIFEST, part)

    def add_file(
        self,
        name: str,
        source: BinaryIO | bytes | bytearray | memoryview | Iterable[bytes],
        *,
        flags: int = 0,
    ) -> int:
        """Stream one entry into the archive and return its entry id."""
        if self._closed:
            raise ArcStateError("archive is already closed")
        if not name or "\x00" in name:
            raise ArcNameError("entry name must be a non-empty NUL-free string")
        try:
            name.encode("utf-8")
        except UnicodeEncodeError as exc:
            raise ArcNameError("entry name is not valid UTF-8") from exc

        entry_id = self._entry_count
        self._entry_count += 1

        running_crc = 0
        total_size = 0
        sequence = 0
        iterator = iter(_iter_chunks(source, self._chunk_size))
        iterator = _normalise(iterator, self._chunk_size)
        try:
            current = next(iterator)
        except StopIteration:
            current = None

        if current is None:
            self._emit(
                fmt.TYPE_DATA,
                fmt.encode_last_fragment(entry_id, 0, b""),
            )
            self._zero_fragment_count += 1
        else:
            while current is not None:
                try:
                    following = next(iterator)
                except StopIteration:
                    following = None
                fragment = bytes(current)
                running_crc = zlib.crc32(fragment, running_crc)
                total_size += len(fragment)
                self._emit(
                    fmt.TYPE_DATA,
                    fmt.encode_data_fragment(entry_id, sequence, fragment)
                    if following is not None
                    else fmt.encode_last_fragment(entry_id, sequence, fragment),
                )
                sequence += 1
                current = following

        record = fmt.encode_entry(name, total_size, running_crc, flags)
        self._buffer_manifest(record)
        return entry_id

    def close(self) -> None:
        """Flush the remaining manifest bytes and the terminal header."""
        if self._closed:
            return
        self._closed = True
        fixed = fmt.encode_header_fixed(
            self._flags,
            self._packet_count + 1,
            self._entry_count,
            self._manifest_size,
            self._zero_fragment_count,
        )
        if len(fixed) + len(self._manifest_buffer) > fmt.PAYLOAD_CAPACITY:
            raise ArcFormatError("terminal header overflow")
        header_payload = fixed + bytes(self._manifest_buffer)
        self._manifest_buffer.clear()
        self._write(fmt.encode_short_packet(fmt.TYPE_HEADER, header_payload))
        self._packet_count += 1

    def __enter__(self) -> "ArchiveWriter":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def _iter_chunks(source, chunk_size: int):
    if isinstance(source, (bytes, bytearray, memoryview)):
        view = memoryview(source)
        for offset in range(0, len(view), chunk_size):
            yield view[offset : offset + chunk_size]
        return
    if hasattr(source, "read"):
        while True:
            chunk = source.read(chunk_size)
            if not chunk:
                return
            yield chunk
        return
    for chunk in source:
        if chunk:
            yield chunk


def _normalise(iterator, chunk_size: int):
    pending = bytearray()
    for chunk in iterator:
        pending.extend(chunk)
        while len(pending) >= chunk_size:
            yield bytes(pending[:chunk_size])
            del pending[:chunk_size]
    if pending:
        yield bytes(pending)
