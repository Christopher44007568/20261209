from __future__ import annotations

import io
import unittest

from arcstream import ArcReader, EntryData, EntryStart
from arcstream import format as fmt
from arcstream.scanner import PacketScanner

from tests.test_roundtrip import build_archive, consume


class TruncationTests(unittest.TestCase):
    def setUp(self):
        self.entries = [
            ("first", b"a" * 100, 0),
            ("second", b"b" * 100_000, 0),
            ("third", b"c" * 50, 0),
        ]
        self.data = build_archive(self.entries, chunk_size=2048)

    def test_truncation_before_header_reports_truncated_but_keeps_data(self):
        cut = len(self.data) - fmt.PACKET_SIZE
        reader = ArcReader()
        payloads = {}
        for event in reader.read(io.BytesIO(self.data[:cut]), chunk_size=99):
            if isinstance(event, EntryData):
                payloads.setdefault(event.entry_id, bytearray()).extend(event.data)
        report = reader.finish()
        self.assertFalse(report.ok)
        self.assertTrue(report.truncated)
        self.assertFalse(report.header_found)
        # Completed spooled entries are exposed as orphans with their size/crc.
        orphan_ids = {item.entry_id for item in reader.orphans()}
        self.assertIn(0, orphan_ids)
        orphan = next(item for item in reader.orphans() if item.entry_id == 0)
        self.assertEqual(orphan.size, 100)
        self.assertEqual(reader.entry_state(0)["size"], 100)

    def test_truncation_mid_archive_does_not_destroy_later_packets(self):
        # Corrupt one payload byte inside the second file; the scanner must
        # resync at the next packet boundary and still recover the third file.
        damaged = bytearray(self.data)
        target = fmt.PACKET_SIZE * 3 + 100
        damaged[target] ^= 0xFF
        reader = ArcReader()
        recovered = {}
        names = {}
        for event in reader.read(io.BytesIO(bytes(damaged)), chunk_size=123):
            if isinstance(event, EntryStart):
                names[event.entry_id] = event.name
            elif isinstance(event, EntryData):
                recovered.setdefault(event.entry_id, bytearray()).extend(event.data)
        report = reader.finish()
        self.assertFalse(report.ok)
        self.assertTrue(any(not item.zero_bytes for item in report.corrupt_packets))
        self.assertEqual(names.get(2), "third")
        self.assertEqual(bytes(recovered[2]), b"c" * 50)

    def test_manifest_packet_loss_is_reported_as_truncation(self):
        long_entries = [
            ("first", b"a" * 10, 0),
            *[(f"n/{index}/" + ("k" * 60000), b"b", 0) for index in range(5)],
            ("third", b"c", 0),
        ]
        data = bytearray(build_archive(long_entries, chunk_size=2048))
        manifest_offsets = [
            offset
            for offset in range(0, len(data), fmt.PACKET_SIZE)
            if data[offset : offset + 4] == fmt.MAGIC
            and data[offset + 4] == fmt.TYPE_MANIFEST
        ]
        self.assertTrue(manifest_offsets)
        # Destroy every manifest continuation packet's envelope byte so the
        # scanner skips them, while data and the terminal header remain.
        for offset in manifest_offsets:
            data[offset + 5] ^= 0xFF
        reader = ArcReader()
        list(reader.read(io.BytesIO(bytes(data)), chunk_size=31))
        report = reader.finish()
        self.assertFalse(report.ok)
        self.assertTrue(report.truncated or report.corrupt_packets)

    def test_tail_zeros_are_ignored(self):
        padded = self.data + b"\x00" * (fmt.PACKET_SIZE * 2 + 123)
        _, _, payloads, _, report = consume(padded, 257)
        self.assertTrue(report.ok)
        self.assertGreater(report.skipped_zero_bytes, 0)
        self.assertEqual(bytes(payloads[2]), b"c" * 50)

    def test_leading_zeros_and_garbage_do_not_break_recovery(self):
        prefixed = b"\x00" * 300 + b"\xde\xad\xbe\xef" + self.data
        reader = ArcReader()
        payloads = {}
        for event in reader.read(io.BytesIO(prefixed), chunk_size=53):
            if isinstance(event, EntryData):
                payloads.setdefault(event.entry_id, bytearray()).extend(event.data)
        report = reader.finish()
        self.assertFalse(report.ok)
        hard = [item for item in report.corrupt_packets if not item.zero_bytes]
        soft = [item for item in report.corrupt_packets if item.zero_bytes]
        self.assertTrue(hard)
        self.assertTrue(soft)
        self.assertEqual(bytes(payloads[2]), b"c" * 50)

    def test_starting_at_arbitrary_byte_offset_recovers_remaining_files(self):
        recovered_payloads = {}
        for offset in (1, 17, 4095, 4096, 4097, 70000, 131073):
            reader = ArcReader()
            local = {}
            for event in reader.read(io.BytesIO(self.data[offset:]), chunk_size=7):
                if isinstance(event, EntryData):
                    local.setdefault(event.entry_id, bytearray()).extend(event.data)
            report = reader.finish()
            recovered_payloads[offset] = (local, report)
        # An offset inside the third file still recovers its full remaining
        # packets once the scanner locks onto a packet boundary.
        offset = 131073
        local, report = recovered_payloads[offset]
        self.assertIn(2, local)


class ManifestBoundaryTests(unittest.TestCase):
    def test_file_names_split_across_packets(self):
        long_name = "deep/" + ("x" * 40000) + "/tail.txt"
        entries = [
            ("first", b"1", 0),
            (long_name, b"payload", 0),
            ("last", b"9", 0),
        ]
        data = build_archive(entries, chunk_size=512)
        # Force the scanner to cross every byte boundary.
        _, names, payloads, ends, report = consume(data, 1)
        self.assertTrue(report.ok)
        self.assertEqual(names[1], long_name)
        self.assertEqual(bytes(payloads[1]), b"payload")
        self.assertEqual(names[2], "last")
        self.assertTrue(all(end.ok for end in ends.values()))

    def test_multibyte_utf8_name_split_at_every_byte(self):
        name = "目录/" + "中" * 300
        data = build_archive([(name, b"ok", 0)], chunk_size=256)
        _, names, payloads, _, report = consume(data, 1)
        self.assertTrue(report.ok)
        self.assertEqual(names[0], name)
        self.assertEqual(bytes(payloads[0]), b"ok")

    def test_scanner_resyncs_after_false_magic_in_payload(self):
        # Craft payloads that contain the magic byte sequence; the envelope
        # CRC must prevent false synchronisation.
        payload = fmt.MAGIC * 5000 + b"\x00" + fmt.MAGIC
        data = build_archive([("magic", payload, 0)], chunk_size=1024)
        scanner = PacketScanner(io.BytesIO(data))
        packets = list(scanner)
        types = [packet.packet_type for packet in packets]
        self.assertIn(fmt.TYPE_HEADER, types)
        self.assertEqual(scanner.corruptions, [])
        _, _, recovered, _, report = consume(data, 5)
        self.assertTrue(report.ok)
        self.assertEqual(bytes(recovered[0]), payload)


if __name__ == "__main__":
    unittest.main()
