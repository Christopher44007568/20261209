"""Throughput benchmark from Python.

Scans an existing columnar file (default: the one produced by
`colfilter_bench`) and reports GB/s for count and index-collect scans.

Usage: python3 bench.py [path] [rows_for_generated_file]
"""

import os
import subprocess
import sys
import time

import colfilter

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_PATH = "/tmp/colfilter_bench.colf"


def ensure_file(path, rows):
    if os.path.exists(path):
        return
    bench_bin = os.path.join(HERE, "..", "target", "release", "colfilter_bench")
    subprocess.run([bench_bin, path, str(rows)], check=True)


def throughput(path, column, op, value, collect, repeat=3):
    best = None
    for _ in range(repeat):
        start = time.perf_counter()
        if collect:
            out = colfilter.scan_indices(path, column, op, value)
            hits = len(out) // 8
        else:
            hits = colfilter.scan_count(path, column, op, value)
        elapsed = time.perf_counter() - start
        if best is None or elapsed < best[0]:
            best = (elapsed, hits)
    elapsed, hits = best
    size = os.path.getsize(path)
    return hits, elapsed, size / elapsed / 1e9


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_PATH
    rows = int(sys.argv[2]) if len(sys.argv) > 2 else 300_000_000
    ensure_file(path, rows)
    meta = colfilter.info(path)
    print(f"file: {path}  rows={meta['rows']}  size={os.path.getsize(path)/1e9:.3f} GB")

    for label, op, value in [
        ("sel~50%", "<", 0),
        ("sel~100%", ">=", -(2**63)),
        ("sel~0%", "<", -(2**63)),
    ]:
        hits, elapsed, gbps = throughput(path, "v", op, value, collect=False)
        print(f"count  {label}: hits={hits:>12}  {elapsed*1e3:8.1f} ms  {gbps:6.2f} GB/s")

    hits, elapsed, gbps = throughput(path, "v", "<", 0, collect=True)
    print(f"indices sel~50% (bytes copy): hits={hits:>12}  {elapsed*1e3:8.1f} ms  {gbps:6.2f} GB/s")

    # Zero-copy collect into a preallocated numpy buffer.
    import numpy as np

    out = np.empty(rows, dtype=np.uint64)
    best = None
    for _ in range(3):
        start = time.perf_counter()
        hits = colfilter.scan_indices_into(path, "v", "<", 0, out)
        elapsed = time.perf_counter() - start
        if best is None or elapsed < best[0]:
            best = (elapsed, hits)
    elapsed, hits = best
    gbps = os.path.getsize(path) / elapsed / 1e9
    print(f"indices sel~50% (into buf):   hits={hits:>12}  {elapsed*1e3:8.1f} ms  {gbps:6.2f} GB/s")


if __name__ == "__main__":
    main()
