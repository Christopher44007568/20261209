//! CSR sparse matrix-vector multiplication (SpMV) kernel with a C ABI.
//!
//! Design notes:
//! - COO input is canonicalized on construction: entries are stably binned by
//!   row, sorted by column within each row, and duplicate (row, col) pairs are
//!   summed into a single stored entry. The result is deterministic and
//!   independent of how duplicates were ordered in the input.
//! - Empty rows are stored as zero-length CSR segments and yield exactly 0.0.
//! - All arithmetic is plain IEEE-754 f64 in a fixed summation order, so
//!   extreme values (inf, -inf, NaN, subnormals) propagate predictably.
//! - Steady-state memory is exactly one CSR copy:
//!   8*(nrows+1) + 4*nnz + 8*nnz bytes. No COO arrays are retained.

use std::slice;

pub const SPMV_OK: i32 = 0;
pub const SPMV_ERR_NULL: i32 = 1;
pub const SPMV_ERR_SHAPE: i32 = 2;
pub const SPMV_ERR_INDEX: i32 = 3;
pub const SPMV_ERR_ALLOC: i32 = 4;

/// Insertion-sort threshold for within-row (col, val) sorting.
const INSERTION_LIMIT: usize = 24;

#[derive(Debug)]
pub struct CsrMatrix {
    nrows: usize,
    ncols: usize,
    indptr: Box<[u64]>,
    indices: Box<[u32]>,
    data: Box<[f64]>,
}

impl CsrMatrix {
    pub fn nrows(&self) -> usize {
        self.nrows
    }

    pub fn ncols(&self) -> usize {
        self.ncols
    }

    pub fn nnz(&self) -> usize {
        self.data.len()
    }

    /// Exact bytes held by this component (steady-state resident memory).
    pub fn nbytes(&self) -> usize {
        (self.indptr.len() * 8) + (self.indices.len() * 4) + (self.data.len() * 8)
    }

    /// y = A @ x, overwriting y. Deterministic left-to-right row sums.
    pub fn matvec(&self, x: &[f64], y: &mut [f64]) {
        debug_assert_eq!(x.len(), self.ncols);
        debug_assert_eq!(y.len(), self.nrows);
        for i in 0..self.nrows {
            let start = self.indptr[i] as usize;
            let end = self.indptr[i + 1] as usize;
            let mut acc = 0.0f64;
            for p in start..end {
                acc += self.data[p] * x[self.indices[p] as usize];
            }
            y[i] = acc;
        }
    }
}

/// In-place insertion sort of (cols, vals) pairs by column. Stable.
fn insertion_sort_pairs(cols: &mut [u32], vals: &mut [f64]) {
    for i in 1..cols.len() {
        let c = cols[i];
        let v = vals[i];
        let mut j = i;
        while j > 0 && cols[j - 1] > c {
            cols[j] = cols[j - 1];
            vals[j] = vals[j - 1];
            j -= 1;
        }
        cols[j] = c;
        vals[j] = v;
    }
}

/// Stable bottom-up merge sort of (cols, vals) pairs by column,
/// using `scratch_c` / `scratch_v` as reusable workspaces.
fn merge_sort_pairs(
    cols: &mut [u32],
    vals: &mut [f64],
    scratch_c: &mut Vec<u32>,
    scratch_v: &mut Vec<f64>,
) {
    let n = cols.len();
    scratch_c.clear();
    scratch_v.clear();
    if scratch_c.try_reserve(n).is_err() || scratch_v.try_reserve(n).is_err() {
        // Fall back to insertion sort if the scratch allocation fails.
        insertion_sort_pairs(cols, vals);
        return;
    }
    scratch_c.resize(n, 0);
    scratch_v.resize(n, 0.0);

    let mut width = INSERTION_LIMIT;
    // Pre-sort small runs in place.
    for chunk in cols.chunks_mut(width).zip(vals.chunks_mut(width)) {
        insertion_sort_pairs(chunk.0, chunk.1);
    }
    let (mut src_c, mut dst_c): (&mut [u32], &mut [u32]) = (cols, scratch_c.as_mut_slice());
    let (mut src_v, mut dst_v): (&mut [f64], &mut [f64]) = (vals, scratch_v.as_mut_slice());
    let mut passes = 0u32;
    while width < n {
        let mut lo = 0;
        while lo < n {
            let mid = (lo + width).min(n);
            let hi = (lo + 2 * width).min(n);
            // Merge src[lo..mid] and src[mid..hi] into dst[lo..hi] (stable).
            let (mut i, mut j, mut k) = (lo, mid, lo);
            while i < mid && j < hi {
                if src_c[j] < src_c[i] {
                    dst_c[k] = src_c[j];
                    dst_v[k] = src_v[j];
                    j += 1;
                } else {
                    dst_c[k] = src_c[i];
                    dst_v[k] = src_v[i];
                    i += 1;
                }
                k += 1;
            }
            while i < mid {
                dst_c[k] = src_c[i];
                dst_v[k] = src_v[i];
                i += 1;
                k += 1;
            }
            while j < hi {
                dst_c[k] = src_c[j];
                dst_v[k] = src_v[j];
                j += 1;
                k += 1;
            }
            lo += 2 * width;
        }
        std::mem::swap(&mut src_c, &mut dst_c);
        std::mem::swap(&mut src_v, &mut dst_v);
        width *= 2;
        passes += 1;
    }
    // Ensure the final result lives in the original slices.
    if passes % 2 == 1 {
        dst_c.copy_from_slice(src_c);
        dst_v.copy_from_slice(src_v);
    }
}

/// Build a canonical CSR matrix from COO triplets.
///
/// Duplicates are summed (input order among equal keys is preserved, so the
/// summation order is deterministic). Empty rows are valid. Index bounds are
/// validated; any violation returns an error code instead of risking UB.
fn build_csr(
    nrows: usize,
    ncols: usize,
    rows: &[u64],
    cols: &[u64],
    vals: &[f64],
) -> Result<CsrMatrix, i32> {
    if ncols > u32::MAX as usize {
        return Err(SPMV_ERR_SHAPE); // column indices are stored as u32
    }
    let nnz = rows.len();
    if cols.len() != nnz || vals.len() != nnz {
        return Err(SPMV_ERR_SHAPE);
    }

    // Pass 1: histogram of row lengths (stored shifted by one).
    let mut indptr: Vec<u64> = Vec::new();
    if indptr.try_reserve_exact(nrows + 1).is_err() {
        return Err(SPMV_ERR_ALLOC);
    }
    indptr.resize(nrows + 1, 0);
    for &r in rows {
        if r as usize >= nrows {
            return Err(SPMV_ERR_INDEX);
        }
        indptr[r as usize + 1] += 1;
    }
    // Prefix sum: indptr[r] = start offset of row r.
    for i in 0..nrows {
        indptr[i + 1] += indptr[i];
    }

    let mut indices: Vec<u32> = Vec::new();
    let mut data: Vec<f64> = Vec::new();
    if indices.try_reserve_exact(nnz).is_err() || data.try_reserve_exact(nnz).is_err() {
        return Err(SPMV_ERR_ALLOC);
    }
    indices.resize(nnz, 0);
    data.resize(nnz, 0.0);

    // Pass 2: stable placement by row, using indptr itself as the cursor
    // (shifted back afterwards), so no extra O(nrows) workspace is needed.
    for k in 0..nnz {
        let c = cols[k] as usize;
        if c >= ncols {
            return Err(SPMV_ERR_INDEX);
        }
        let pos = indptr[rows[k] as usize] as usize;
        indices[pos] = c as u32;
        data[pos] = vals[k];
        indptr[rows[k] as usize] += 1;
    }
    for i in (1..=nrows).rev() {
        indptr[i] = indptr[i - 1];
    }
    indptr[0] = 0;

    // Pass 3: sort each row by column so duplicates become adjacent.
    let mut scratch_c: Vec<u32> = Vec::new();
    let mut scratch_v: Vec<f64> = Vec::new();
    for r in 0..nrows {
        let s = indptr[r] as usize;
        let e = indptr[r + 1] as usize;
        if e - s > INSERTION_LIMIT {
            merge_sort_pairs(
                &mut indices[s..e],
                &mut data[s..e],
                &mut scratch_c,
                &mut scratch_v,
            );
        } else {
            insertion_sort_pairs(&mut indices[s..e], &mut data[s..e]);
        }
    }
    drop(scratch_c);
    drop(scratch_v);

    // Pass 4: in-place compaction, summing adjacent equal columns.
    let mut write = 0usize;
    for r in 0..nrows {
        let s = indptr[r] as usize;
        let e = indptr[r + 1] as usize;
        indptr[r] = write as u64;
        let row_out = write;
        for p in s..e {
            let c = indices[p];
            let v = data[p];
            if write > row_out && indices[write - 1] == c {
                data[write - 1] += v;
            } else {
                indices[write] = c;
                data[write] = v;
                write += 1;
            }
        }
    }
    indptr[nrows] = write as u64;
    indices.truncate(write);
    data.truncate(write);

    Ok(CsrMatrix {
        nrows,
        ncols,
        indptr: indptr.into_boxed_slice(),
        indices: indices.into_boxed_slice(),
        data: data.into_boxed_slice(),
    })
}

// ---------------------------------------------------------------------------
// C ABI
// ---------------------------------------------------------------------------

unsafe fn slice_from_raw<'a, T>(ptr: *const T, len: usize) -> Result<&'a [T], i32> {
    if len == 0 {
        return Ok(&[]);
    }
    if ptr.is_null() {
        return Err(SPMV_ERR_NULL);
    }
    Ok(slice::from_raw_parts(ptr, len))
}

/// Build a matrix from COO triplets. `out` receives an opaque handle on
/// success. Duplicates are summed; rows/cols bounds are validated.
///
/// # Safety
/// `rows`, `cols`, `vals` must each point to `nnz` valid elements (or be null
/// when `nnz == 0`); `out` must point to a valid `*mut CsrMatrix` slot.
#[no_mangle]
pub unsafe extern "C" fn spmv_from_coo(
    nrows: u64,
    ncols: u64,
    nnz: u64,
    rows: *const u64,
    cols: *const u64,
    vals: *const f64,
    out: *mut *mut CsrMatrix,
) -> i32 {
    if out.is_null() {
        return SPMV_ERR_NULL;
    }
    *out = std::ptr::null_mut();
    let nnz = nnz as usize;
    let rows = match slice_from_raw(rows, nnz) {
        Ok(s) => s,
        Err(e) => return e,
    };
    let cols = match slice_from_raw(cols, nnz) {
        Ok(s) => s,
        Err(e) => return e,
    };
    let vals = match slice_from_raw(vals, nnz) {
        Ok(s) => s,
        Err(e) => return e,
    };
    match build_csr(nrows as usize, ncols as usize, rows, cols, vals) {
        Ok(m) => {
            *out = Box::into_raw(Box::new(m));
            SPMV_OK
        }
        Err(e) => e,
    }
}

/// Build a matrix directly from CSR arrays (copied once, exactly 1x storage).
///
/// # Safety
/// `indptr` must point to `nrows + 1` valid u64 values with
/// `indptr[0] == 0`, non-decreasing, `indptr[nrows] == nnz`; `indices` and
/// `data` must each point to `nnz` valid elements.
#[no_mangle]
pub unsafe extern "C" fn spmv_from_csr(
    nrows: u64,
    ncols: u64,
    indptr: *const u64,
    indices: *const u32,
    data: *const f64,
    nnz: u64,
    out: *mut *mut CsrMatrix,
) -> i32 {
    if out.is_null() {
        return SPMV_ERR_NULL;
    }
    *out = std::ptr::null_mut();
    let nrows_us = nrows as usize;
    let nnz_us = nnz as usize;
    if ncols > u32::MAX as u64 {
        return SPMV_ERR_SHAPE;
    }
    let indptr = match slice_from_raw(indptr, nrows_us.saturating_add(1)) {
        Ok(s) => s,
        Err(e) => return e,
    };
    if indptr.len() != nrows_us + 1 || indptr[0] != 0 || indptr[nrows_us] != nnz {
        return SPMV_ERR_SHAPE;
    }
    let indices = match slice_from_raw(indices, nnz_us) {
        Ok(s) => s,
        Err(e) => return e,
    };
    let data = match slice_from_raw(data, nnz_us) {
        Ok(s) => s,
        Err(e) => return e,
    };
    for i in 0..nrows_us {
        if indptr[i] > indptr[i + 1] || indptr[i + 1] > nnz {
            return SPMV_ERR_SHAPE;
        }
    }
    for &c in indices {
        if c as u64 >= ncols {
            return SPMV_ERR_INDEX;
        }
    }
    let m = CsrMatrix {
        nrows: nrows_us,
        ncols: ncols as usize,
        indptr: indptr.to_vec().into_boxed_slice(),
        indices: indices.to_vec().into_boxed_slice(),
        data: data.to_vec().into_boxed_slice(),
    };
    *out = Box::into_raw(Box::new(m));
    SPMV_OK
}

/// y = A @ x. `x` must have `ncols` elements, `y` must have `nrows`.
///
/// # Safety
/// `mat` must be a live handle from `spmv_from_coo`/`spmv_from_csr`;
/// `x` and `y` must point to `x_len` / `y_len` valid f64 elements.
#[no_mangle]
pub unsafe extern "C" fn spmv_matvec(
    mat: *const CsrMatrix,
    x: *const f64,
    x_len: u64,
    y: *mut f64,
    y_len: u64,
) -> i32 {
    if mat.is_null() {
        return SPMV_ERR_NULL;
    }
    let m = &*mat;
    if x_len as usize != m.ncols || y_len as usize != m.nrows {
        return SPMV_ERR_SHAPE;
    }
    let xs = match slice_from_raw(x, m.ncols) {
        Ok(s) => s,
        Err(e) => return e,
    };
    if m.nrows > 0 && y.is_null() {
        return SPMV_ERR_NULL;
    }
    let ys: &mut [f64] = if m.nrows == 0 {
        &mut []
    } else {
        slice::from_raw_parts_mut(y, m.nrows)
    };
    m.matvec(xs, ys);
    SPMV_OK
}

/// Query matrix shape: writes (nrows, ncols, nnz) into the out params.
///
/// # Safety
/// All non-null out params must point to valid u64 slots.
#[no_mangle]
pub unsafe extern "C" fn spmv_shape(
    mat: *const CsrMatrix,
    nrows: *mut u64,
    ncols: *mut u64,
    nnz: *mut u64,
) -> i32 {
    if mat.is_null() {
        return SPMV_ERR_NULL;
    }
    let m = &*mat;
    if !nrows.is_null() {
        *nrows = m.nrows as u64;
    }
    if !ncols.is_null() {
        *ncols = m.ncols as u64;
    }
    if !nnz.is_null() {
        *nnz = m.nnz() as u64;
    }
    SPMV_OK
}

/// Exact bytes of matrix storage held by this component.
///
/// # Safety
/// `mat` must be a live handle.
#[no_mangle]
pub unsafe extern "C" fn spmv_nbytes(mat: *const CsrMatrix) -> u64 {
    if mat.is_null() {
        return 0;
    }
    (*mat).nbytes() as u64
}

/// Release a matrix handle. Safe to call with null.
///
/// # Safety
/// `mat` must not be used after this call.
#[no_mangle]
pub unsafe extern "C" fn spmv_free(mat: *mut CsrMatrix) {
    if !mat.is_null() {
        drop(Box::from_raw(mat));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn naive(rows: &[u64], cols: &[u64], vals: &[f64], nrows: usize, x: &[f64]) -> Vec<f64> {
        let mut y = vec![0.0f64; nrows];
        for k in 0..rows.len() {
            y[rows[k] as usize] += vals[k] * x[cols[k] as usize];
        }
        y
    }

    fn assert_bits_eq(got: &[f64], want: &[f64]) {
        assert_eq!(got.len(), want.len());
        for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
            assert!(
                g.to_bits() == w.to_bits() || (g.is_nan() && w.is_nan()),
                "mismatch at {i}: got {g:e} (bits {:x}), want {w:e} (bits {:x})",
                g.to_bits(),
                w.to_bits()
            );
        }
    }

    #[test]
    fn duplicates_are_summed() {
        // (0,1) appears 3 times, interleaved with other entries.
        let rows = [0u64, 0, 1, 0, 2, 0];
        let cols = [1u64, 2, 0, 1, 0, 1];
        let vals = [1.0, 5.0, 7.0, 2.0, 3.0, 4.0];
        let m = build_csr(3, 3, &rows, &cols, &vals).unwrap();
        assert_eq!(m.nnz(), 4); // 6 entries -> 4 unique (row, col)
        let x = [10.0, 100.0, 1000.0];
        let mut y = [0.0f64; 3];
        m.matvec(&x, &mut y);
        // Duplicate merge sums in input order: ((1+2)+4) = 7.
        assert_eq!(y[0], 7.0 * 100.0 + 5.0 * 1000.0);
        assert_eq!(y[1], 7.0 * 10.0);
        assert_eq!(y[2], 3.0 * 10.0);
    }

    #[test]
    fn empty_rows_and_matrix() {
        let m = build_csr(4, 3, &[3], &[2], &[1.5]).unwrap();
        assert_eq!(m.nnz(), 1);
        let x = [1.0, 2.0, 4.0];
        let mut y = [9.0f64; 4];
        m.matvec(&x, &mut y);
        assert_eq!(y, [0.0, 0.0, 0.0, 6.0]);

        // Fully empty matrix and zero-sized shapes must not panic.
        let empty = build_csr(5, 5, &[], &[], &[]).unwrap();
        let mut y5 = [1.0f64; 5];
        empty.matvec(&[0.0; 5], &mut y5);
        assert_eq!(y5, [0.0; 5]);
        let zero = build_csr(0, 0, &[], &[], &[]).unwrap();
        zero.matvec(&[], &mut []);
    }

    #[test]
    fn extreme_values_propagate() {
        let inf = f64::INFINITY;
        let nan = f64::NAN;
        let rows = [0u64, 0, 1, 2, 3, 3];
        let cols = [0u64, 1, 0, 0, 0, 1];
        let vals = [1e308, 2.0, inf, -inf, nan, 5e-324];
        let m = build_csr(4, 2, &rows, &cols, &vals).unwrap();
        let x = [2.0, 1e308];
        let mut y = [0.0f64; 4];
        m.matvec(&x, &mut y);
        let want = naive(&rows, &cols, &vals, 4, &x);
        // Same canonical order: duplicates (3,0)/(3,1) merged in input order.
        assert!(y[0].is_infinite()); // 1e308*2 overflows to inf
        assert_eq!(y[1], inf);
        assert_eq!(y[2], -inf);
        assert!(y[3].is_nan());
        assert_bits_eq(&y, &want);
    }

    #[test]
    fn invalid_indices_are_rejected() {
        assert_eq!(
            build_csr(2, 2, &[2], &[0], &[1.0]).unwrap_err(),
            SPMV_ERR_INDEX
        );
        assert_eq!(
            build_csr(2, 2, &[0], &[2], &[1.0]).unwrap_err(),
            SPMV_ERR_INDEX
        );
    }

    /// Deterministic xorshift64* PRNG so tests need no external crates.
    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            self.0 = x;
            x.wrapping_mul(0x2545F4914F6CDD1D)
        }
        fn below(&mut self, n: u64) -> u64 {
            self.next() % n
        }
        fn f64(&mut self) -> f64 {
            // Uniform in [-2, 2), full 53-bit mantissa.
            let u = (self.next() >> 11) as f64 / (1u64 << 53) as f64;
            u * 4.0 - 2.0
        }
    }

    #[test]
    fn large_random_matches_naive() {
        let nrows = 50_000usize;
        let ncols = 50_000usize;
        let nnz = 1_000_000usize;
        let mut rng = Rng(0x9E3779B97F4A7C15);
        let mut rows = Vec::with_capacity(nnz);
        let mut cols = Vec::with_capacity(nnz);
        let mut vals = Vec::with_capacity(nnz);
        for _ in 0..nnz {
            // Small row space modulo forces plenty of duplicates + empty rows.
            rows.push(rng.below(nrows as u64 / 2));
            cols.push(rng.below(ncols as u64 / 4));
            vals.push(rng.f64());
        }
        let m = build_csr(nrows, ncols, &rows, &cols, &vals).unwrap();
        assert!(m.nnz() < nnz, "duplicates should have been merged");
        assert_eq!(m.nbytes(), 8 * (nrows + 1) + 12 * m.nnz());

        let x: Vec<f64> = (0..ncols).map(|_| rng.f64()).collect();
        let mut y = vec![0.0f64; nrows];
        m.matvec(&x, &mut y);

        // Reference: accumulate per (row, col) in a map, then sum per row in
        // increasing column order to mirror the canonical CSR order.
        use std::collections::BTreeMap;
        let mut acc: Vec<BTreeMap<u64, f64>> = (0..nrows).map(|_| BTreeMap::new()).collect();
        for k in 0..nnz {
            *acc[rows[k] as usize].entry(cols[k]).or_insert(0.0) += vals[k];
        }
        let mut want = vec![0.0f64; nrows];
        for (r, row) in acc.iter().enumerate() {
            let mut s = 0.0f64;
            for (&c, &v) in row {
                s += v * x[c as usize];
            }
            want[r] = s;
        }
        assert_bits_eq(&y, &want);
    }
}
