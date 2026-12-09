"""Memory check: scan a multi-GB file in a numpy-free Python process and
verify peak RSS stays under 64 MB.

Run directly:  python3 memcheck.py [path]
Or as a check: python3 memcheck.py [path] --assert

Deliberately imports no numpy: the process baseline is the bare
interpreter plus the colfilter extension. Scanning is streaming, so RSS
stays flat; only materialized results would add memory, so index
collection here uses bounded outputs (as any 64 MB-capped consumer
must).
"""

import array
import resource
import sys

import colfilter

LIMIT_KB = 64 * 1024


def peak_rss_kb():
    # ru_maxrss is in kilobytes on Linux.
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "/tmp/colfilter_bench.colf"
    do_assert = "--assert" in sys.argv

    baseline = peak_rss_kb()
    meta = colfilter.info(path)
    rows = meta["rows"]

    # Streaming count scans over the full 2.4 GB column, several
    # selectivities: 50%, 100%, 0%, and a rare equality (~0%).
    total = 0
    for op, value in [("<", 0), (">=", -(2**63)), ("<", -(2**63)), ("==", 42)]:
        total += colfilter.scan_count(path, "v", op, value)
    mid = peak_rss_kb()

    # Bounded index collection: ~1M expected hits for == 2**60 on
    # uniform random i64 data is ~0, so use a 0.5%-selectivity range.
    cap = 2_000_000  # 16 MB output budget, well under the limit
    out = array.array("Q", bytes(cap * 8))
    hits = colfilter.scan_indices_into(path, "v", "<", -(2**63) + (2**63 // 200), out)
    assert hits <= cap
    total += hits

    peak = peak_rss_kb()
    print(f"rows={rows}  total_hits={total}  collected={hits}")
    print(f"baseline RSS:   {baseline/1024:.1f} MB")
    print(f"after counts:   {mid/1024:.1f} MB")
    print(f"peak RSS:       {peak/1024:.1f} MB  (limit 64 MB)")
    if do_assert:
        assert peak < LIMIT_KB, f"peak RSS {peak} KB exceeds {LIMIT_KB} KB"
        print("MEMORY CHECK PASSED")


if __name__ == "__main__":
    main()
