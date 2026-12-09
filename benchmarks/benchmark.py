"""Memory and throughput benchmark for arcstream.

Archives are streamed through temporary files so the measured process RSS
reflects the reader/writer buffers, not the archive itself.  Peak RSS must
stay flat as the archive total size grows.
"""

from __future__ import annotations

import gc
import os
import resource
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from arcstream import ArcReader, ArchiveWriter, EntryData  # noqa: E402

CHUNK_SIZE = 32 * 1024


def rss_mib() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def build_archive(path: str, total_bytes: int) -> None:
    pattern = bytes(index % 256 for index in range(CHUNK_SIZE))
    with open(path, "wb", buffering=0) as handle:
        with ArchiveWriter(handle, chunk_size=CHUNK_SIZE) as writer:
            remaining = total_bytes
            entry_id = 0
            while remaining > 0:
                size = min(remaining, CHUNK_SIZE * 4)

                def source(limit=size):
                    for offset in range(0, limit, CHUNK_SIZE):
                        yield pattern[: min(CHUNK_SIZE, limit - offset)]

                writer.add_file(f"dir/entry-{entry_id}.bin", source())
                remaining -= size
                entry_id += 1


def read_archive(path: str, feed_size: int = 4096) -> int:
    reader = ArcReader()
    seen = 0
    with open(path, "rb", buffering=0) as handle:
        for event in reader.iter_chunks(iter(lambda: handle.read(feed_size), b"")):
            if isinstance(event, EntryData):
                seen += len(event.data)
    report = reader.finish()
    if not report.ok:
        raise AssertionError("benchmark archive failed verification")
    return seen


def main() -> None:
    sizes = [1 * 1024 * 1024, 8 * 1024 * 1024, 32 * 1024 * 1024]
    print(f"baseline RSS: {rss_mib():.2f} MiB")
    print(f"{'archive':>8} {'peak RSS':>10} {'seconds':>9} {'delta RSS':>10}")
    previous = rss_mib()
    for size in sizes:
        gc.collect()
        with tempfile.NamedTemporaryFile(delete=False, prefix="arcbench-") as tmp:
            path = tmp.name
        try:
            build_archive(path, size)
            start = time.perf_counter()
            seen = read_archive(path)
            elapsed = time.perf_counter() - start
        finally:
            os.unlink(path)
        assert seen == size
        peak = rss_mib()
        print(
            f"{size // (1024 * 1024):>6}M "
            f"{peak:>8.2f}M {elapsed:>9.3f} "
            f"{peak - previous:>+8.2f}M"
        )
        previous = peak


if __name__ == "__main__":
    main()
