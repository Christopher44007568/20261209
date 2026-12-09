from __future__ import annotations

import io
import os
import random
import tempfile
import unittest
import zlib
from pathlib import Path

from arcstream import (
    ArcReader,
    ArchiveWriter,
    EntryData,
    EntryEnd,
    EntryStart,
)
from arcstream import format as fmt


def build_archive(entries, *, chunk_size=32 * 1024) -> bytes:
    buffer = io.BytesIO()
    with ArchiveWriter(buffer, chunk_size=chunk_size) as writer:
        for entry in entries:
            name, payload = entry[0], entry[1]
            flags = entry[2] if len(entry) > 2 else 0
            writer.add_file(name, payload, flags=flags)
    return buffer.getvalue()


def split_at(data: bytes, positions: list[int]) -> list[bytes]:
    chunks = []
    previous = 0
    for position in positions:
        chunks.append(data[previous:position])
        previous = position
    chunks.append(data[previous:])
    return [chunk for chunk in chunks if chunk]


def every_split(data: bytes, step: int) -> list[bytes]:
    return [data[index : index + step] for index in range(0, len(data), step)]


def consume(data: bytes, chunk_size: int):
    reader = ArcReader()
    payloads: dict[int, bytearray] = {}
    names: dict[int, str] = {}
    ends: dict[int, EntryEnd] = {}
    starts: list[EntryStart] = []
    for event in reader.read(io.BytesIO(data), chunk_size=chunk_size):
        if isinstance(event, EntryStart):
            starts.append(event)
            names[event.entry_id] = event.name
            payloads[event.entry_id] = bytearray()
        elif isinstance(event, EntryData):
            payloads[event.entry_id].extend(event.data)
        elif isinstance(event, EntryEnd):
            ends[event.entry_id] = event
    report = reader.finish()
    return starts, names, payloads, ends, report


class RoundTripTests(unittest.TestCase):
    def test_basic_roundtrip_with_empty_file_and_unicode_name(self):
        entries = [
            ("a.txt", b"hello world", 0),
            ("dir/中文-文件.bin", bytes(range(256)) * 10, fmt.FLAG_EXECUTABLE),
            ("empty", b"", 0),
        ]
        data = build_archive(entries)
        starts, names, payloads, ends, report = consume(data, 1)
        self.assertTrue(report.ok)
        self.assertEqual(report.packet_count, len(data) // fmt.PACKET_SIZE + 1)
        self.assertEqual(names, {0: "a.txt", 1: "dir/中文-文件.bin", 2: "empty"})
        for entry_id, (_, payload, _) in enumerate(entries):
            self.assertEqual(bytes(payloads[entry_id]), payload)
            self.assertTrue(ends[entry_id].ok)
            self.assertEqual(ends[entry_id].actual_crc, zlib.crc32(payload))
        self.assertEqual(len(starts), 3)

    def test_result_is_independent_of_chunk_boundaries(self):
        entries = [
            ("one", b"x" * 10, 0),
            ("two", os.urandom(200_000), 0),
            ("three", b"", 0),
        ]
        data = build_archive(entries, chunk_size=4096)
        baseline = consume(data, 1 << 20)
        rng = random.Random(42)
        for _ in range(8):
            positions = sorted(rng.sample(range(1, len(data)), rng.randint(1, 12)))
            reader = ArcReader()
            chunks = split_at(data, positions)
            events = list(reader.iter_chunks(chunks))
            report = reader.finish()
            self.assertTrue(report.ok)
            base_events = list(ArcReader().read(io.BytesIO(data)))
            self.assertEqual(
                [(type(event), getattr(event, "entry_id", None)) for event in events],
                [(type(event), getattr(event, "entry_id", None)) for event in base_events],
            )

    def test_byte_at_a_time_and_odd_splits(self):
        data = build_archive([("a", b"abc"), ("b", b"d" * 70000)])
        for step in (1, 2, 3, 7, 13, 64, 4096):
            starts, names, payloads, ends, report = consume(data, step)
            self.assertTrue(report.ok, step)
            self.assertEqual(bytes(payloads[0]), b"abc")
            self.assertEqual(bytes(payloads[1]), b"d" * 70000)

    def test_writer_normalises_oversized_generator_chunks(self):
        buffer = io.BytesIO()
        with ArchiveWriter(buffer, chunk_size=1024) as writer:
            writer.add_file("big", (b"y" * 5000 for _ in range(5)))
        _, _, payloads, _, report = consume(buffer.getvalue(), 333)
        self.assertTrue(report.ok)
        self.assertEqual(bytes(payloads[0]), b"y" * 25000)

    def test_many_fragments_keep_sequence_and_content(self):
        payload = bytes((index * 31) % 251 for index in range(500_000))
        buffer = io.BytesIO()
        with ArchiveWriter(buffer, chunk_size=2048) as writer:
            writer.add_file("multi", payload)
            writer.add_file("after", b"tail")
        starts, names, payloads, ends, report = consume(buffer.getvalue(), 97)
        self.assertTrue(report.ok)
        self.assertEqual(bytes(payloads[0]), payload)
        self.assertEqual(bytes(payloads[1]), b"tail")
        self.assertTrue(ends[0].ok and ends[1].ok)

    def test_full_capacity_packets_roundtrip_next_to_short_packets(self):
        big = b"m" * (fmt.PAYLOAD_CAPACITY - fmt.DATA_FIXED_SIZE)
        data = build_archive([("full", big), ("small", b"end")])
        _, _, payloads, _, report = consume(data, 7)
        self.assertTrue(report.ok)
        self.assertEqual(bytes(payloads[0]), big)
        self.assertEqual(bytes(payloads[1]), b"end")

    def test_extract_to_disk_rejects_path_escape(self):
        data = build_archive([("../escape", b"nope", 0)])
        with tempfile.TemporaryDirectory() as tmp:
            reader = ArcReader()
            with self.assertRaises(Exception):
                reader.extract(io.BytesIO(data), tmp)

    def test_extract_to_disk_roundtrip(self):
        entries = [("bin/run", b"#!/bin/sh\ntrue\n", fmt.FLAG_EXECUTABLE)]
        data = build_archive(entries)
        with tempfile.TemporaryDirectory() as tmp:
            report = ArcReader().extract(io.BytesIO(data), tmp)
            path = Path(tmp) / "bin" / "run"
            self.assertTrue(report.ok)
            self.assertEqual(path.read_bytes(), entries[0][1])
            self.assertTrue(os.access(path, os.X_OK))


if __name__ == "__main__":
    unittest.main()
