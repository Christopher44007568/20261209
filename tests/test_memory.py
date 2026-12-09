from __future__ import annotations

import io
import tracemalloc
import unittest

from arcstream import ArcReader, ArchiveWriter, EntryData


def make_archive(entry_count: int, entry_size: int) -> bytes:
    buffer = io.BytesIO()
    payload = b"z" * entry_size
    with ArchiveWriter(buffer, chunk_size=4096) as writer:
        for index in range(entry_count):
            writer.add_file(f"d/e-{index}.dat", payload)
    return buffer.getvalue()


def reader_peak(data: bytes) -> int:
    tracemalloc.start()
    try:
        reader = ArcReader()
        total = 0
        for event in reader.iter_chunks(
            data[offset : offset + 517]
            for offset in range(0, len(data), 517)
        ):
            if isinstance(event, EntryData):
                total += len(event.data)
        report = reader.finish()
        self_check = report.ok and total
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    if not self_check:
        raise AssertionError("archive did not verify during memory test")
    return peak


class MemoryBoundTests(unittest.TestCase):
    def test_reader_peak_memory_is_flat_as_archive_grows(self):
        small = reader_peak(make_archive(4, 8000))
        large = reader_peak(make_archive(64, 8000))
        # The 16x larger archive may add manifest metadata, but raw file
        # buffers must not scale: allow a tight envelope, not linear growth.
        self.assertLess(large, small * 2 + 256 * 1024)

    def test_writer_does_not_buffer_file_payloads(self):
        tracemalloc.start()
        try:
            retained = []

            def sink(packet: bytes) -> None:
                # Only retain a bounded reference, mimicking a socket/disk write.
                if len(retained) < 2:
                    retained.append(packet)

            writer = ArchiveWriter(sink, chunk_size=4096)

            def huge_source():
                block = b"q" * 4096
                for _ in range(2000):
                    yield block

            writer.add_file("streamed", huge_source())
            writer.close()
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        # 8 MiB streamed through bounded buffers; peak stays in the KiB range.
        self.assertLess(peak, 512 * 1024)


if __name__ == "__main__":
    unittest.main()
