from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import fastlex


def dense_document(size: int) -> bytes:
    unit = b'{"id":12345,"name":"alpha beta","active":true,"score":-12.5}'
    count = max(1, size // len(unit))
    return b"[" + b",".join([unit] * count) + b"]"


def long_string_document(size: int) -> bytes:
    return b'"' + b"a" * max(1, size - 2) + b'"'


def unicode_document(size: int) -> bytes:
    unit = '"你好，世界\\ud83d\\ude00\\u4f60\\u597d"'.encode()
    count = max(1, size // len(unit))
    return b"[" + b",".join([unit] * count) + b"]"


def mixed_documents(size: int, count: int = 64) -> list[bytes]:
    each = max(1024, size // count)
    documents = []
    for index in range(count):
        name = bytes([ord("a") + index % 26]) * (index % 4096 + 1)
        prefix = b'{"id":' + str(index).encode() + b',"name":"' + name + b'"}'
        if index % 3 == 0:
            document = prefix
        elif index % 3 == 1:
            document = prefix + b" " * (each - len(prefix) - 2) + b" "
        else:
            document = b'{"unicode":"\\u4f60\\u597d","value":' + \
                str(index).encode() + b"}"
        documents.append(document)
    return documents


def measure(name: str, documents: list[bytes], rounds: int, target: float):
    for _ in range(2):
        fastlex.scan_many(documents)
    start = time.perf_counter()
    for _ in range(rounds):
        fastlex.scan_many(documents)
    elapsed = time.perf_counter() - start
    total = sum(len(item) for item in documents) * rounds
    mbps = total / (1024.0 * 1024.0) / elapsed
    status = "PASS" if mbps >= target else "FAIL"
    print(f"{name:<22} {mbps:8.1f} MB/s  {status}")
    return mbps >= target


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", type=int, default=16 << 20)
    parser.add_argument("--rounds", type=int, default=8)
    parser.add_argument("--target", type=float, default=250.0)
    args = parser.parse_args()

    print(f"fastlex {fastlex.__version__}, C ABI {fastlex.native_version()}")
    documents = {
        "dense tokens": [dense_document(args.size)],
        "long string": [long_string_document(args.size)],
        "unicode + escapes": [unicode_document(args.size)],
        "mixed batch": mixed_documents(args.size),
    }
    passed = True
    for name, batch in documents.items():
        passed &= measure(name, batch, args.rounds, args.target)
    if not passed:
        print("throughput target not met", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
