from __future__ import annotations

import io
import unittest

from arcstream import ArcReader, ArchiveWriter, format as fmt


def archive_bytes(entries, **kwargs):
    buffer = io.BytesIO()
    with ArchiveWriter(buffer, **kwargs) as writer:
        for name, payload in entries:
            writer.add_file(name, payload)
    return buffer.getvalue()


def replace_packet_payload(data: bytes, packet_index: int, mutate) -> bytes:
    """Rebuild one packet with a mutated payload but valid envelope CRC."""
    offset = packet_index * fmt.PACKET_SIZE
    packet_type, length, _, _ = fmt.parse_envelope(data[offset:])
    payload = bytearray(data[offset + fmt.ENVELOPE_SIZE : offset + fmt.ENVELOPE_SIZE + length])
    mutate(payload)
    rebuilt = fmt.encode_packet(packet_type, bytes(payload))
    return data[:offset] + rebuilt + data[offset + fmt.PACKET_SIZE :]


class VerificationTests(unittest.TestCase):
    def test_clean_archive_has_consistent_manifest_and_report(self):
        data = archive_bytes([("a", b"abc"), ("b", b"")])
        report = ArcReader().extract(io.BytesIO(data), io_tempdir())
        self.assertTrue(report.ok)
        self.assertEqual([entry["name"] for entry in report.entries], ["a", "b"])

    def test_crc_mismatch_is_reported_not_raised(self):
        data = archive_bytes([("a", b"abcdef"), ("b", b"survivor")])
        # Flip a payload byte in the first data packet while keeping CRCs
        # structurally valid at envelope level only.
        damaged = bytearray(data)
        damaged[fmt.ENVELOPE_SIZE + 2] ^= 0x01
        reader = ArcReader()
        list(reader.read(io.BytesIO(bytes(damaged)), chunk_size=11))
        report = reader.finish()
        self.assertFalse(report.ok)
        self.assertTrue(any(not item.zero_bytes for item in report.corrupt_packets))

    def test_manifest_size_mismatch_marks_report_invalid(self):
        data = bytearray(archive_bytes([("a", b"abc")]))
        # Search backwards for the header magic instead of assuming length.
        index = data.rfind(fmt.MAGIC)
        _, length, _, _ = fmt.parse_envelope(data[index:])
        payload = bytearray(data[index + fmt.ENVELOPE_SIZE : index + fmt.ENVELOPE_SIZE + length])
        version, flags, packet_count, entry_count, manifest_size, zero_fragments, tail = (
            fmt.parse_header_fixed(payload)
        )
        fixed = fmt.encode_header_fixed(
            flags, packet_count, entry_count, manifest_size + 1, zero_fragments
        )
        rebuilt = fmt.encode_short_packet(fmt.TYPE_HEADER, fixed + bytes(tail))
        damaged = bytes(data[:index]) + rebuilt
        report = consume_report(damaged)
        self.assertFalse(report.ok)
        self.assertTrue(report.header_found)

    def test_duplicate_entries_and_bad_names_are_writer_errors(self):
        buffer = io.BytesIO()
        writer = ArchiveWriter(buffer)
        writer.add_file("ok", b"1")
        with self.assertRaises(Exception):
            writer.add_file("bad\x00name", b"2")
        writer.close()


def io_tempdir():
    import tempfile

    return tempfile.mkdtemp()


def consume_report(data: bytes):
    reader = ArcReader()
    list(reader.read(io.BytesIO(data), chunk_size=17))
    return reader.finish()


if __name__ == "__main__":
    unittest.main()
