"""On-disk packet format for arcstream archives.

An archive is a sequence of fixed-size packets.  Every packet starts with
the same 16-byte envelope, so a reader can regain synchronisation from any
byte position by scanning for a magic that also passes its envelope CRC.

Envelope (big endian)::

    offset  size  field
    0       4     magic b"ARC1"
    4       1     packet type
    5       4     payload length N (N <= PAYLOAD_CAPACITY)
    9       4     CRC-32/ISO-HDLC over the payload bytes
    13      4     envelope CRC, CRC-32 over bytes 0..12
    17      N     payload
    17+N    ...   zero padding up to PACKET_SIZE

Mid-stream packets are always exactly PACKET_SIZE bytes; the final packet
may be shorter.  Trailing zero bytes after the last packet are ignored, so
truncation and zero-filled tails remain recoverable.

The manifest (entry records) is itself a byte stream spread over the header
packet and zero or more TYPE_MANIFEST continuation packets.  An entry record
- including its UTF-8 file name - may therefore be split across packets.
"""

from __future__ import annotations

import struct
import zlib

MAGIC = b"ARC1"
ENVELOPE_SIZE = 17
PACKET_SIZE = 1 << 16  # 65536
PAYLOAD_CAPACITY = PACKET_SIZE - ENVELOPE_SIZE

TYPE_DATA = 1
TYPE_MANIFEST = 2
TYPE_HEADER = 3
KNOWN_TYPES = frozenset((TYPE_DATA, TYPE_MANIFEST, TYPE_HEADER))

FLAG_EXECUTABLE = 1

# Terminal header payload:
#   u8  version, u8 flags, u64 packet_count, u32 entry_count,
#   u32 manifest_size, u32 zero_fragment_count
FORMAT_VERSION = 1
HEADER_FIXED_SIZE = 22

# Manifest entry record: u16 name_len, u8 flags, u64 size, u32 crc, name bytes.
ENTRY_FIXED_SIZE = 15

# Data payload: u32 entry id, u32 fragment sequence (high bit = LAST flag),
# then file bytes.
DATA_FIXED_SIZE = 8
DATA_LAST_FLAG = 0x80000000
DATA_SEQUENCE_MASK = 0x7FFFFFFF

_ENVELOPE_HEADER = struct.Struct(">4sBII")
_HEADER = struct.Struct(">BBQIII")
_ENTRY = struct.Struct(">HBQI")
_DATA = struct.Struct(">II")


def crc32(data: bytes | bytearray | memoryview) -> int:
    """CRC-32/ISO-HDLC, returned as an unsigned 32-bit integer."""
    return zlib.crc32(data) & 0xFFFFFFFF


def encode_packet(packet_type: int, payload: bytes) -> bytes:
    """Encode one full, zero-padded packet."""
    length = len(payload)
    if length > PAYLOAD_CAPACITY:
        raise ValueError("payload exceeds packet capacity")
    head = _ENVELOPE_HEADER.pack(MAGIC, packet_type, length, crc32(payload))
    envelope = head + struct.pack(">I", crc32(head))
    padding = PACKET_SIZE - ENVELOPE_SIZE - length
    return envelope + payload + (b"\x00" * padding)


def encode_short_packet(packet_type: int, payload: bytes) -> bytes:
    """Encode the final packet without padding."""
    length = len(payload)
    if length > PAYLOAD_CAPACITY:
        raise ValueError("payload exceeds packet capacity")
    head = _ENVELOPE_HEADER.pack(MAGIC, packet_type, length, crc32(payload))
    return head + struct.pack(">I", crc32(head)) + payload


def parse_envelope(buffer: bytes | bytearray | memoryview):
    """Return ``(packet_type, payload_length, payload_crc, envelope_crc)``."""
    magic, packet_type, length, payload_crc = _ENVELOPE_HEADER.unpack(bytes(buffer[:13]))
    if magic != MAGIC:
        raise ValueError("bad magic")
    envelope_crc = int.from_bytes(bytes(buffer[13:17]), "big")
    return packet_type, length, payload_crc, envelope_crc


def envelope_crc_matches(buffer: bytes | bytearray | memoryview) -> bool:
    expected = int.from_bytes(bytes(buffer[13:17]), "big")
    return crc32(memoryview(buffer)[:13]) == expected


def encode_header_fixed(
    flags: int,
    packet_count: int,
    entry_count: int,
    manifest_size: int,
    zero_fragment_count: int,
) -> bytes:
    return _HEADER.pack(
        FORMAT_VERSION,
        flags,
        packet_count,
        entry_count,
        manifest_size,
        zero_fragment_count,
    )


def parse_header_fixed(payload: bytes | bytearray | memoryview):
    """Return the fixed header fields plus the in-packet manifest tail."""
    if len(payload) < HEADER_FIXED_SIZE:
        raise ValueError("header payload too short")
    (
        version,
        flags,
        packet_count,
        entry_count,
        manifest_size,
        zero_fragment_count,
    ) = _HEADER.unpack(
        bytes(payload[:HEADER_FIXED_SIZE])
    )
    return (
        version,
        flags,
        packet_count,
        entry_count,
        manifest_size,
        zero_fragment_count,
        memoryview(payload)[HEADER_FIXED_SIZE:],
    )


def encode_entry(name: str, size: int, entry_crc: int, entry_flags: int) -> bytes:
    name_bytes = name.encode("utf-8")
    if len(name_bytes) > 0xFFFF:
        raise ValueError("entry name longer than 65535 UTF-8 bytes")
    return _ENTRY.pack(len(name_bytes), entry_flags, size, entry_crc) + name_bytes


def parse_entry_head(buffer: bytes | bytearray | memoryview):
    """Return ``(name_length, flags, size, crc)`` from a 15-byte record head."""
    if len(buffer) < ENTRY_FIXED_SIZE:
        raise ValueError("truncated entry record")
    return _ENTRY.unpack(bytes(buffer[:ENTRY_FIXED_SIZE]))


def encode_data_fragment(entry_id: int, sequence: int, chunk: bytes) -> bytes:
    return _DATA.pack(entry_id, sequence & DATA_SEQUENCE_MASK) + chunk


def encode_last_fragment(entry_id: int, sequence: int, chunk: bytes) -> bytes:
    return _DATA.pack(entry_id, (sequence & DATA_SEQUENCE_MASK) | DATA_LAST_FLAG) + chunk


def parse_data_fragment(payload: bytes | bytearray | memoryview):
    if len(payload) < DATA_FIXED_SIZE:
        raise ValueError("data payload too short")
    entry_id, raw = _DATA.unpack(bytes(payload[:DATA_FIXED_SIZE]))
    last = bool(raw & DATA_LAST_FLAG)
    sequence = raw & DATA_SEQUENCE_MASK
    return entry_id, sequence, last, memoryview(payload)[DATA_FIXED_SIZE:]


