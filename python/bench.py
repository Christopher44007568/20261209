"""Correctness, performance and memory validation for the Rust SpMV kernel.

Checks the three contract points:
  1. Duplicate indices, empty rows and extreme values never change results.
  2. 1,000,000 non-zeros: y = A @ x completes well under 20 ms.
  3. Resident memory of the component stays below 1.2x matrix storage.

Run:  python3 python/bench.py
"""

import math
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from spmv import SpmvMatrix  # noqa: E402


def reference_y(rows, cols, vals, nrows, x):
    """Canonical reference: sum duplicates in input order per (row, col),
    then accumulate each row left-to-right in ascending column order.
    This mirrors the Rust kernel's deterministic order bit-for-bit."""
    acc = [dict() for _ in range(nrows)]
    for r, c, v in zip(rows, cols, vals):
        d = acc[r]
        d[c] = d.get(c, 0.0) + v
    y = []
    for d in acc:
        s = 0.0
        for c in sorted(d):
            s += d[c] * x[c]
        y.append(s)
    return y


def same_float(a, b):
    if math.isnan(a) and math.isnan(b):
        return True
    return a == b  # inf compares equal to inf; exact bits elsewhere


def check_case(name, rows, cols, vals, shape, x):
    m = SpmvMatrix.from_coo(rows, cols, vals, shape)
    got = list(m.matvec(x))
    want = reference_y(rows, cols, vals, shape[0], x)
    m.close()
    ok = all(same_float(g, w) for g, w in zip(got, want))
    status = "ok" if ok else "FAIL"
    print("  [%s] %s" % (status, name))
    if not ok:
        raise AssertionError("case %r mismatch:\n got  %r\n want %r"
                             % (name, got, want))


def correctness():
    print("correctness (edge cases vs pure-Python reference):")
    inf, nan = float("inf"), float("nan")

    check_case("duplicates interleaved",
               [0, 0, 1, 0, 2, 0], [1, 2, 0, 1, 0, 1],
               [1.0, 5.0, 7.0, 2.0, 3.0, 4.0], (3, 3), [10.0, 100.0, 1000.0])

    check_case("empty rows everywhere",
               [3], [2], [1.5], (5, 4), [1.0, 2.0, 4.0, 8.0])

    check_case("empty matrix", [], [], [], (4, 3), [1.0, 2.0, 3.0])

    check_case("extreme values",
               [0, 0, 1, 2, 3, 3], [0, 1, 0, 0, 0, 1],
               [1e308, 2.0, inf, -inf, nan, 5e-324], (4, 2), [2.0, 1e308])

    check_case("huge cancellation",
               [0, 0, 0], [0, 1, 2], [1e16, 1.0, -1e16], (1, 3),
               [1.0, 1.0, 1.0])

    rng = random.Random(20261209)
    rows, cols, vals = [], [], []
    nrows = ncols = 200
    for _ in range(5000):
        rows.append(rng.randrange(nrows // 2))  # forces empty rows
        cols.append(rng.randrange(ncols // 4))  # forces duplicates
        vals.append(rng.uniform(-1e6, 1e6))
    x = [rng.uniform(-1, 1) for _ in range(ncols)]
    check_case("random fuzz 5k nnz", rows, cols, vals, (nrows, ncols), x)


def rss_bytes():
    with open("/proc/self/status") as fh:
        for line in fh:
            if line.startswith("VmRSS"):
                return int(line.split()[1]) * 1024
    return 0


def build_large(nnz=1_000_000, nrows=100_000, ncols=100_000, seed=7,
                dup_frac=0.1):
    """1M-entry COO with guaranteed duplicates and empty rows."""
    rng = random.Random(seed)
    rows, cols, vals = [], [], []
    row_space = nrows // 2   # half the rows stay empty
    col_space = ncols // 4   # heavy duplicate collisions
    r_add, c_add, v_add = rows.append, cols.append, vals.append
    randrange, uniform = rng.randrange, rng.uniform
    n_dup = int(nnz * dup_frac)
    for _ in range(nnz - n_dup):
        r_add(randrange(row_space))
        c_add(randrange(col_space))
        v_add(uniform(-2.0, 2.0))
    # Explicit duplicates: same (row, col) as an earlier entry, new value.
    for _ in range(n_dup):
        k = randrange(len(rows))
        r_add(rows[k])
        c_add(cols[k])
        v_add(uniform(-2.0, 2.0))
    x = [uniform(-1.0, 1.0) for _ in range(ncols)]
    return rows, cols, vals, (nrows, ncols), x


def large_correctness(m, rows, cols, vals, shape, x):
    print("correctness (1,000,000 nnz vs pure-Python reference):")
    got = list(m.matvec(x))
    want = reference_y(rows, cols, vals, shape[0], x)
    ok = all(same_float(g, w) for g, w in zip(got, want))
    print("  [%s] bit-exact match over %d rows (stored nnz=%d, merged %d dups)"
          % ("ok" if ok else "FAIL", shape[0], m.nnz,
             len(rows) - m.nnz))
    if not ok:
        raise AssertionError("1M nnz result mismatch")
    return m


def performance(m, x, budget_ms=20.0, repeats=50):
    print("performance (y = A @ x, %d stored nnz):" % m.nnz)
    m.matvec(x)  # warm-up: page in the CSR arrays
    samples = []
    for _ in range(repeats):
        t0 = time.perf_counter_ns()
        m.matvec(x)
        samples.append((time.perf_counter_ns() - t0) / 1e6)
    samples.sort()
    best, med = samples[0], samples[len(samples) // 2]
    print("  best %.3f ms | median %.3f ms | budget %.1f ms -> %s"
          % (best, med, budget_ms,
             "ok" if med < budget_ms else "FAIL"))
    if med >= budget_ms:
        raise AssertionError("performance budget exceeded")


def memory(m, rows, cols, vals, shape):
    print("memory (resident vs matrix storage):")
    nnz_stored = m.nnz
    csr_storage = 8 * (shape[0] + 1) + 12 * nnz_stored  # canonical CSR bytes
    coo_input = 24 * len(rows)                          # Python-side COO bytes
    comp = m.nbytes
    print("  component holds   : %d bytes (%.2f MB)" % (comp, comp / 2**20))
    print("  canonical CSR     : %d bytes (%.2f MB)" % (csr_storage, csr_storage / 2**20))
    print("  ratio vs CSR      : %.3fx (limit 1.20x) -> %s"
          % (comp / csr_storage, "ok" if comp <= 1.2 * csr_storage else "FAIL"))
    print("  ratio vs COO input: %.3fx" % (comp / coo_input))
    if comp > 1.2 * csr_storage:
        raise AssertionError("memory budget exceeded")


def main():
    correctness()
    rows, cols, vals, shape, x = build_large()
    import gc
    gc.collect()
    rss0 = rss_bytes()
    m = SpmvMatrix.from_coo(rows, cols, vals, shape)
    gc.collect()
    rss1 = rss_bytes()
    print("process RSS delta from construction: %+.2f MB (component holds "
          "%.2f MB)" % ((rss1 - rss0) / 2**20, m.nbytes / 2**20))
    large_correctness(m, rows, cols, vals, shape, x)
    memory(m, rows, cols, vals, shape)
    m.close()
    del rows, cols, vals
    # Performance: >= 1M *stored* non-zeros (duplicates would only shrink it).
    prows, pcols, pvals, pshape, px = build_large(
        nnz=1_001_000, nrows=100_000, ncols=100_000, seed=99, dup_frac=0.0)
    pm = SpmvMatrix.from_coo(prows, pcols, pvals, pshape)
    del prows, pcols, pvals
    performance(pm, px)
    pm.close()
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
