# 20261209

Repository initialized for 20261209.

## ftreduce — fault-tolerant reduction component

Parallel sum over 4 or 8 worker processes that survives a single worker
exit and still returns the unique deterministic result.

Guarantees:
- Unique result: deterministic shard boundaries and a fixed-order
  compensated (Neumaier) final reduction, so a run with a failure returns
  the bit-identical value of a run without one.
- Exactly-once: a shard partial is committed atomically and accepted
  once; a lost shard is recomputed from scratch, never partially
  accumulated twice. Faster recovery never offsets duplicate accumulation.
- Error <= 1e-6 on a single machine (measured against `math.fsum`).
- Recovery well under 10 s: only the lost shard is recomputed, reassigned
  to a surviving worker immediately after detection.

Usage:

    python3 -m ftreduce --procs 4 --size 1000000
    python3 -m ftreduce --procs 8 --size 1000000 --fail-rank 3

Tests (stdlib unittest, no dependencies):

    python3 -m unittest discover -s tests -v
