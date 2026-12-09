"""Reproducible acceptance checks for correctness, latency, speed, and memory."""

from __future__ import annotations

import os
import random
import tempfile
import time
import tracemalloc

from . import iter_events, iter_file_events, parse_document
from .model import event_digest
from .parser import DEFAULT_CHUNK_SIZE, MarkdownParser, parse_events


def corpus(repeat: int = 12000) -> str:
    unit = (
        "Paragraph with *emphasis*, **strong**, `code`, and [link][r].\n"
        "A second plain line keeps the paragraph flowing.\n\n"
        "[r]: https://example.test/path \"reference title\"\n\n"
        "- outer\n"
        "  - middle\n"
        "    - inner\n\n"
        "```python\n"
        "for value in range(4):\n"
        "    print(value)\n"
        "```\n\n"
    )
    return unit * repeat


def random_chunks(data: bytes, rounds: int = 40) -> list[list[bytes]]:
    rng = random.Random(0x5EED)
    output: list[list[bytes]] = []
    for _ in range(rounds):
        parts: list[bytes] = []
        sizes = [rng.randint(1, 257) for _ in range(len(data))]
        pos = 0
        for size in sizes:
            if pos >= len(data):
                break
            parts.append(data[pos : pos + size])
            pos += size
        if pos < len(data):
            parts.append(data[pos:])
        output.append(parts)
    return output


def check_correctness(document: str) -> None:
    expected = parse_document(document)
    expected_events = event_digest(parse_events(document))
    for size in (1, 2, 3, 7, 31, 4097, len(document)):
        actual = parse_document(document, chunk_size=size)
        if actual.digest() != expected.digest():
            raise AssertionError(f"AST hash mismatch at chunk size {size}")
        if event_digest(parse_events(document, chunk_size=size)) != expected_events:
            raise AssertionError(f"event hash mismatch at chunk size {size}")
    data = document.encode()
    for parts in random_chunks(data, rounds=12):
        parser = MarkdownParser()
        for part in parts:
            parser.feed_into(part, lambda event: None)
        parser.finish_into(lambda event: None)
        if parser.document.digest() != expected.digest():
            raise AssertionError("AST hash mismatch under random chunks")


def first_content_event_latency(document: str) -> int:
    parser = MarkdownParser(build_ast=False)
    consumed = 0
    delivered = None
    for start in range(0, len(document), 4 * 1024):
        chunk = document[start : start + 4 * 1024]
        consumed += len(chunk)

        def capture(event):
            nonlocal delivered
            if delivered is None and event.kind in (
                "block_start",
                "reference_definition",
            ):
                delivered = consumed

        parser.feed_into(chunk, capture)
        if delivered is not None:
            break
    if delivered is None:
        parser.finish_into(lambda event: None)
        delivered = len(document)
    return delivered


def throughput(document: str) -> tuple[float, float, float]:
    def stream_once():
        for _event in iter_events(document, chunk_size=DEFAULT_CHUNK_SIZE):
            pass

    def whole_once():
        parsed = parse_document(document, chunk_size=DEFAULT_CHUNK_SIZE)
        parsed.canonical_json()
        parsed.digest()

    stream_best = min(measure(stream_once) for _ in range(3))
    whole_best = min(measure(whole_once) for _ in range(3))
    size_mb = len(document.encode("utf-8")) / 1_000_000
    return size_mb / stream_best, size_mb / whole_best, whole_best / stream_best


def measure(function) -> float:
    start = time.perf_counter()
    function()
    return time.perf_counter() - start


def memory_ratio(size_mb: int = 8) -> tuple[int, int, float]:
    unit = corpus(1)
    repeat = max(1, size_mb * 1_000_000 // len(unit))
    data = corpus(repeat)
    with tempfile.NamedTemporaryFile(delete=False, dir=os.getcwd()) as handle:
        path = handle.name
        handle.write(data.encode())
        written = len(data)
    del data
    tracemalloc.start()
    try:
        count = 0
        for _event in iter_file_events(path, chunk_size=DEFAULT_CHUNK_SIZE):
            count += 1
        _current, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
        os.unlink(path)
    return written, peak, peak / written


def main() -> int:
    document = corpus()
    print(f"corpus: {len(document) / 1_000_000:.2f} MB")
    check_correctness(corpus(500))
    print("PASS chunk_invariant_ast_and_events")

    latency = first_content_event_latency(document)
    if latency > 128 * 1024:
        raise AssertionError(f"first content event latency {latency} exceeds 128 KiB")
    print(f"PASS first_content_event_latency: {latency} bytes")

    stream_mbps, whole_mbps, ratio = throughput(document)
    if ratio < 1.4:
        raise AssertionError(f"throughput ratio {ratio:.3f} is below 1.4")
    print(
        "PASS throughput_1_4x: "
        f"stream {stream_mbps:.1f} MB/s, whole+hash {whole_mbps:.1f} MB/s, "
        f"ratio {ratio:.2f}x"
    )

    input_bytes, peak, ratio_mem = memory_ratio()
    if ratio_mem > 0.08:
        raise AssertionError(f"peak allocation ratio {ratio_mem:.4f} exceeds 8%")
    print(
        "PASS peak_extra_memory_8pct: "
        f"input {input_bytes / 1_000_000:.1f} MB, peak {peak / 1024:.0f} KiB, "
        f"ratio {ratio_mem * 100:.2f}%"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
