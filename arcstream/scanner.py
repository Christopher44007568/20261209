"""Resynchronising packet scanner.

The scanner turns an arbitrarily chunked byte stream into validated
packets.  After losing synchronisation it searches byte by byte for an
envelope whose magic and envelope CRC both match, then walks fixed-size
packet boundaries.  Corrupt packets are reported as events instead of
aborting the stream, so packets belonging to later entries can still be
recovered.  Memory never exceeds one packet plus one input chunk.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass

from . import format as fmt


@dataclass(slots=True)
class Packet:
    packet_type: int
    payload: bytes
    offset: int
    short: bool


@dataclass(slots=True)
class Corruption:
    """A byte span that had to be skipped to regain synchronisation."""

    offset: int
    length: int
    reason: str
    zero_bytes: bool


class PacketScanner:
    """Yield validated :class:`Packet` objects from streamed byte chunks."""

    def __init__(self, chunks: Iterable[bytes]) -> None:
        self._chunks = iter(chunks)
        self._buffer = bytearray()
        self._stream_offset = 0
        self._synced = False
        self.corruptions: list[Corruption] = []

    def __iter__(self) -> Iterator[Packet]:
        for chunk in self._chunks:
            if chunk:
                self._buffer.extend(chunk)
            yield from self._pump(final=False)
        yield from self._pump(final=True)
        tail = bytes(self._buffer)
        if tail and any(tail):
            self.corruptions.append(
                Corruption(self._stream_offset, len(tail), "truncated packet", False)
            )
        self._buffer.clear()

    def _pump(self, *, final: bool) -> Iterator[Packet]:
        buffer = self._buffer
        while buffer:
            if not self._synced:
                if self._resync(buffer) is None:
                    return
                self._synced = True
            if len(buffer) < fmt.ENVELOPE_SIZE:
                if final:
                    self._corrupt_tail("truncated envelope")
                return
            try:
                packet_type, length, payload_crc, _ = fmt.parse_envelope(buffer)
                envelope_ok = fmt.envelope_crc_matches(buffer)
            except ValueError:
                envelope_ok = False
                packet_type = length = payload_crc = 0

            valid_shape = (
                envelope_ok
                and length <= fmt.PAYLOAD_CAPACITY
                and packet_type in fmt.KNOWN_TYPES
            )
            if not valid_shape:
                self._lose_sync("invalid envelope")
                continue

            packet_bytes = fmt.ENVELOPE_SIZE + length
            frame_bytes = (
                fmt.PACKET_SIZE if packet_bytes < fmt.PACKET_SIZE else packet_bytes
            )
            if len(buffer) < packet_bytes:
                if final:
                    self._corrupt_tail("truncated payload")
                return

            payload = bytes(buffer[fmt.ENVELOPE_SIZE:packet_bytes])
            if fmt.crc32(payload) != payload_crc:
                self._lose_sync("payload crc mismatch")
                continue

            if len(buffer) < frame_bytes:
                if not final:
                    return
                if len(buffer) != packet_bytes:
                    self._corrupt_tail("truncated padding")
                    return
                offset = self._stream_offset
                self._advance(packet_bytes)
                yield Packet(packet_type, payload, offset, True)
                continue

            padding = frame_bytes - packet_bytes
            if any(buffer[packet_bytes:frame_bytes]):
                self._lose_sync("non-zero padding byte")
                continue
            offset = self._stream_offset
            self._advance(frame_bytes)
            yield Packet(packet_type, payload, offset, False)

    def _resync(self, buffer: bytearray) -> int | None:
        """Drop zero/garbage bytes until a credible envelope starts."""
        index = buffer.find(fmt.MAGIC)
        if index < 0:
            keep = len(fmt.MAGIC) - 1
            cut = max(0, len(buffer) - keep)
            self._drop_span(buffer[:cut], "junk")
            del buffer[:cut]
            return None
        if index:
            prefix = bytes(buffer[:index])
            zero_run = len(prefix) - len(prefix.lstrip(b"\x00"))
            if zero_run:
                self._drop_span(prefix[:zero_run], "tail zeros")
            if zero_run < index:
                self._drop_span(prefix[zero_run:], "junk")
            del buffer[:index]
        if len(buffer) < fmt.ENVELOPE_SIZE:
            return None
        if not fmt.envelope_crc_matches(buffer):
            # Skip to just after this magic candidate rather than one byte at
            # a time, keeping corruption records bounded.
            self._drop_span(buffer[: len(fmt.MAGIC)], "junk")
            del buffer[: len(fmt.MAGIC)]
            return None
        return 0

    def _advance(self, packet_bytes: int) -> bool:
        self._stream_offset += packet_bytes
        del self._buffer[:packet_bytes]
        return False

    def _lose_sync(self, reason: str) -> None:
        self._synced = False
        # Advance past the current magic so the next resync scans forward
        # without emitting one corruption record per rejected byte.
        span = bytes(self._buffer[: len(fmt.MAGIC)])
        self._drop_span(span, reason)
        del self._buffer[: len(span)]

    def _corrupt_tail(self, reason: str) -> None:
        span = bytes(self._buffer)
        self._drop_span(span, reason)
        self._buffer.clear()

    def _drop_span(self, data: bytes, reason: str) -> None:
        if not data:
            return
        only_zeros = not any(data)
        self.corruptions.append(
            Corruption(
                offset=self._stream_offset,
                length=len(data),
                reason=reason,
                zero_bytes=only_zeros,
            )
        )
        self._stream_offset += len(data)
