"""NPY reader/writer round trips and the streaming segment/chunk helpers."""

from __future__ import annotations

import array
import tempfile
import unittest
from pathlib import Path

from snapmerge.errors import SnapshotFormatError
from snapmerge.npy import (
    NpyChunkWriter,
    iter_npy_chunks,
    read_npy,
    read_npy_segment,
    write_npy,
)


class NpyTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())

    def test_roundtrip_preserves_float64(self):
        values = array.array("d", [0.0, -1.5, 3.25, 1e-12, 1e12])
        target = self.tmp / "t.npy"
        write_npy(target, values)
        self.assertEqual(list(read_npy(target)), list(values))

    def test_segment_reads_and_buffer_reuse(self):
        values = array.array("d", [float(i) for i in range(10)])
        target = self.tmp / "t.npy"
        write_npy(target, values)
        first = read_npy_segment(target, 2, 4)
        self.assertEqual(list(first), [2.0, 3.0, 4.0, 5.0])
        reused = read_npy_segment(target, 6, 4, out=first)
        self.assertIs(reused, first)
        self.assertEqual(list(reused), [6.0, 7.0, 8.0, 9.0])

    def test_chunk_iteration_reassembles(self):
        values = array.array("d", [float(i) for i in range(257)])
        target = self.tmp / "t.npy"
        write_npy(target, values)
        rebuilt = array.array("d")
        for chunk in iter_npy_chunks(target, 64):
            rebuilt.extend(chunk)
        self.assertEqual(list(rebuilt), list(values))

    def test_chunk_writer_matches_whole_file_writer(self):
        values = array.array("d", [float(i) * 0.5 for i in range(1001)])
        target = self.tmp / "streamed.npy"
        with NpyChunkWriter(target, len(values)) as writer:
            for start in range(0, len(values), 128):
                writer.write(values[start : start + 128])
        self.assertEqual(list(read_npy(target)), list(values))

    def test_chunk_writer_underflow_is_cleaned_up(self):
        target = self.tmp / "short.npy"
        with self.assertRaises(SnapshotFormatError):
            with NpyChunkWriter(target, 4) as writer:
                writer.write(array.array("d", [1.0, 2.0]))
        self.assertFalse(target.exists())

    def test_bad_magic_rejected(self):
        target = self.tmp / "bad.npy"
        target.write_bytes(b"not a npy file at all")
        with self.assertRaises(SnapshotFormatError):
            read_npy(target)


if __name__ == "__main__":
    unittest.main()
