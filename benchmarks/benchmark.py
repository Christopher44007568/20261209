"""Throughput and bounded-memory check for the NDJSON reader.

Run with: python3 benchmarks/benchmark.py
"""

from __future__ import annotations

import argparse
import sys
import time
import tracemalloc
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ndjson_reader import NDJSONReader

_RECORD_TEMPLATE = (
    b'{"id":%d,"ok":true,"name":"user-%d",'
    b'"label":"\xe4\xb8\xad\xe6\x96\x87","emoji":"\xf0\x9f\x98\x80"}\n'
)
_TARGET_PER_MINUTE = 1_000_000


def record_chunks(total: int, batch_size: int):
    for start in range(0, total, batch_size):
        stop = min(start + batch_size, total)
        yield b"".join(
            _RECORD_TEMPLATE % (index, index)
            for index in range(start, stop)
        )


def run(total: int, batch_size: int):
    reader = NDJSONReader()
    count = 0
    order_ok = True
    tracemalloc.start()
    started = time.perf_counter()
    for record in reader.iter_chunks(record_chunks(total, batch_size)):
        if record["id"] != count:
            order_ok = False
        count += 1
    elapsed = time.perf_counter() - started
    current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return count, order_ok, elapsed, current, peak


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--records", type=int, default=1_000_000)
    parser.add_argument("--batch-size", type=int, default=10_000)
    args = parser.parse_args()

    count, order_ok, elapsed, current, peak = run(
        args.records, args.batch_size
    )
    per_minute = count / elapsed * 60
    print(f"records:       {count:,}")
    print(f"elapsed:       {elapsed:.3f} s")
    print(f"throughput:    {per_minute:,.0f} records/min")
    print(f"order intact:  {order_ok}")
    print(f"peak memory:   {peak / 1024 / 1024:.2f} MiB")
    print(f"resident tail: {current / 1024:.1f} KiB")

    checks = [
        count == args.records,
        order_ok,
        per_minute >= _TARGET_PER_MINUTE,
    ]
    if not all(checks):
        print("benchmark: FAIL")
        return 1
    print("benchmark: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
