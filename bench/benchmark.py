#!/usr/bin/env python3
"""End-to-end throughput and hash-drift gate for the Rust rolling hash."""

from __future__ import annotations

import argparse
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from rollsum import DEFAULT_SEED, RollingHash, final_hash, hash_chunks, rolling_hash

TARGET_BYTES_PER_SECOND = 1.5_000_000_000


def deterministic_bytes(length: int) -> bytes:
    return random.Random(0x20261209).randbytes(length)


def random_chunks(data: bytes, seed: int) -> list[bytes]:
    rng = random.Random(seed)
    chunks = []
    offset = 0
    while offset < len(data):
        if rng.randrange(13) == 0:
            chunks.append(b"")
        size = rng.randrange(1, 1 << 19)
        chunks.append(data[offset : offset + size])
        offset += size
    chunks.append(b"")
    return chunks


def scan_rate(data: bytes, passes: int) -> tuple[float, float, int]:
    digest = final_hash(data)
    rates = []
    for pass_index in range(passes):
        started = time.perf_counter()
        current = final_hash(data)
        elapsed = time.perf_counter() - started
        if current != digest:
            raise RuntimeError(
                f"hash drift on pass {pass_index + 1}: "
                f"expected {digest:#018x}, got {current:#018x}"
            )
        rates.append(len(data) / elapsed)
    return max(rates), min(rates), digest


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bytes", type=int, default=128 << 20)
    parser.add_argument("--passes", type=int, default=5)
    parser.add_argument("--chunk-bytes", type=int, default=8 << 20)
    args = parser.parse_args()
    if args.bytes <= 0 or args.passes <= 0 or args.chunk_bytes <= 0:
        parser.error("--bytes, --passes and --chunk-bytes must be positive")

    data = deterministic_bytes(args.bytes)
    rate, slowest, digest = scan_rate(data, args.passes)
    print(
        f"scan: {args.bytes / (1 << 20):.1f} MiB x {args.passes} passes, "
        f"best {rate / 1e9:.3f} GB/s, slowest {slowest / 1e9:.3f} GB/s, "
        f"digest={digest:#018x}"
    )
    if slowest < TARGET_BYTES_PER_SECOND:
        print(
            f"FAIL: slowest pass {slowest / 1e9:.3f} GB/s "
            f"< {TARGET_BYTES_PER_SECOND / 1e9:.3f} GB/s",
            file=sys.stderr,
        )
        return 1

    chunked_data = data[: args.chunk_bytes]
    one_shot = final_hash(chunked_data)
    chunk_set = random_chunks(chunked_data, DEFAULT_SEED)
    first = hash_chunks(chunk_set)
    for repeat in range(4):
        again = hash_chunks(chunk_set)
        if again != first:
            print(f"FAIL: chunk digests drifted on repeat {repeat + 1}", file=sys.stderr)
            return 1
    if first[-1] != one_shot:
        print(
            f"FAIL: chunked digest {first[-1]:#018x} != one-shot {one_shot:#018x}",
            file=sys.stderr,
        )
        return 1
    print(
        f"chunks: {len(chunk_set)} pieces, final digest={one_shot:#018x}, "
        "4 repeated runs identical"
    )

    per_byte_data = chunked_data[: 4 << 20]
    values = rolling_hash(per_byte_data)
    if (values[-1] if values else 0) != final_hash(per_byte_data):
        print("FAIL: per-byte output disagrees with digest scan", file=sys.stderr)
        return 1
    print(f"batch output: {len(values)} u64 values for {len(per_byte_data)} bytes")

    stateful = RollingHash()
    started = time.perf_counter()
    stateful.update(data, emit=False)
    elapsed = time.perf_counter() - started
    stateful_rate = len(data) / elapsed
    if stateful.digest() != digest:
        print("FAIL: stateful scan digest drift", file=sys.stderr)
        return 1
    if stateful_rate < TARGET_BYTES_PER_SECOND:
        print(
            f"FAIL: stateful scan {stateful_rate / 1e9:.3f} GB/s "
            f"< {TARGET_BYTES_PER_SECOND / 1e9:.3f} GB/s",
            file=sys.stderr,
        )
        return 1
    print(f"stateful scan: {stateful_rate / 1e9:.3f} GB/s, digest={stateful.digest():#018x}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
