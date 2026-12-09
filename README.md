# 20261209

Repository initialized for 20261209.

## Rust SpMV component for Python

CSR sparse matrix-vector multiplication (`y = A @ x`) implemented in Rust
with a C ABI, wrapped from Python via `ctypes` (no third-party Python
dependencies; numpy arrays are accepted when numpy is installed).

### Layout

- `rust/` — zero-dependency `cdylib` crate. COO input is canonicalized on
  construction: duplicates are summed in input order, rows are sorted by
  column, empty rows are preserved, and summation order is deterministic so
  IEEE-754 extremes (inf/NaN/subnormal) propagate predictably.
- `python/spmv.py` — `SpmvMatrix` wrapper (`from_coo`, `from_csr`, `matvec`).
- `python/bench.py` — correctness, performance and memory validation.

### Build and validate

```sh
cd rust && cargo build --release && cargo test --release
cd .. && python3 python/bench.py
```

### Contract verified by `bench.py`

- Duplicate indices, empty rows and extreme values never change results
  (bit-exact against a pure-Python canonical reference, incl. 1M nnz with
  100k injected duplicates).
- 1,000,000 stored non-zeros: median `matvec` ≈ 2.2 ms (budget 20 ms).
- Resident memory = exactly one CSR copy (`8*(nrows+1) + 12*nnz` bytes),
  i.e. 1.00x canonical matrix storage, well under the 1.2x limit.
