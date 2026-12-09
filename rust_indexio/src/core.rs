//! Generic, dependency-free gather/scatter engine.
//!
//! Semantics (mirrored exactly by the pure-Python reference):
//!
//! * Indices address an array of length `n` using Python/NumPy style
//!   negative indexing: index `i < 0` means position `n + i`.
//! * Every index is validated before any output is produced or mutated,
//!   so an out-of-bounds index rejects the whole batch atomically.
//! * Duplicate indices on a scatter are resolved in input order with
//!   last-write-wins semantics: the write carrying the greatest batch
//!   position always becomes the final value, regardless of any bounded
//!   reordering used internally for throughput.
//! * Empty batches are valid and have deterministic results (gather
//!   produces an empty output; scatter changes nothing).

use crate::error::IndexError;

/// Normalize one signed index against an array of length `n`.
///
/// Returns the concrete `usize` position, or `IndexOutOfBounds` when the
/// index cannot address `n` elements.
#[inline]
pub fn normalize_index(index: i64, n: usize) -> Result<usize, IndexError> {
    let len = n as i64;
    let resolved = if index >= 0 { index } else { index + len };
    if resolved < 0 || resolved >= len {
        Err(IndexError::IndexOutOfBounds)
    } else {
        Ok(resolved as usize)
    }
}

/// Validate every index before touching data. This two-phase structure is
/// what makes out-of-bounds rejection atomic for the whole batch.
#[inline]
fn validate(indices: &[i64], n: usize) -> Result<(), IndexError> {
    for &raw in indices {
        normalize_index(raw, n)?;
    }
    Ok(())
}

/// Gather: copy `indices` positions of `source` into `out`.
///
/// `out` must have the same length as `indices`. Repeated indices simply
/// read the same source position repeatedly.
pub fn gather<T: Copy>(source: &[T], indices: &[i64], out: &mut [T]) -> Result<(), IndexError> {
    if out.len() != indices.len() {
        return Err(IndexError::LengthMismatch);
    }
    validate(indices, source.len())?;
    for (slot, &raw) in out.iter_mut().zip(indices.iter()) {
        // Safety of the index is guaranteed by `validate` above.
        let position = normalize_index(raw, source.len()).unwrap();
        *slot = source[position];
    }
    Ok(())
}

/// Scatter: write `values` into `target` at `indices`, merging duplicate
/// indices with stable last-write-wins semantics.
///
/// The forward scan makes the last occurrence of any position the final
/// write, which is identical to applying the batch as an ordered sequence
/// of single writes. No write is ever silently dropped.
pub fn scatter<T: Copy>(target: &mut [T], indices: &[i64], values: &[T]) -> Result<(), IndexError> {
    if indices.len() != values.len() {
        return Err(IndexError::LengthMismatch);
    }
    validate(indices, target.len())?;
    for (&raw, &value) in indices.iter().zip(values.iter()) {
        let position = normalize_index(raw, target.len()).unwrap();
        target[position] = value;
    }
    Ok(())
}

/// Scratch memory in bytes needed by a scatter of `batch` elements.
///
/// The forward-scan engine needs no auxiliary buffer beyond the caller's
/// arrays, so the answer is always zero; the function exists so callers can
/// document the bounded-memory guarantee programmatically.
pub fn scratch_bytes(batch: usize) -> usize {
    let _ = batch;
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalize_positive_negative_and_oob() {
        assert_eq!(normalize_index(0, 4), Ok(0));
        assert_eq!(normalize_index(3, 4), Ok(3));
        assert_eq!(normalize_index(-1, 4), Ok(3));
        assert_eq!(normalize_index(-4, 4), Ok(0));
        assert_eq!(normalize_index(4, 4), Err(IndexError::IndexOutOfBounds));
        assert_eq!(normalize_index(-5, 4), Err(IndexError::IndexOutOfBounds));
        assert_eq!(
            normalize_index(i64::MIN, 4),
            Err(IndexError::IndexOutOfBounds)
        );
    }

    #[test]
    fn empty_arrays_only_accept_zero() {
        assert_eq!(normalize_index(0, 0), Err(IndexError::IndexOutOfBounds));
        assert_eq!(normalize_index(-1, 0), Err(IndexError::IndexOutOfBounds));
    }

    #[test]
    fn gather_basic_and_negative() {
        let source = [10i64, 20, 30, 40];
        let indices = [0, -1, 2, 0];
        let mut out = [0i64; 4];
        gather(&source, &indices, &mut out).unwrap();
        assert_eq!(out, [10, 40, 30, 10]);
    }

    #[test]
    fn scatter_last_write_wins_in_order() {
        let mut target = [0i64; 4];
        let indices = [2i64, 0, 2, -2, 2];
        let values = [1i64, 2, 3, 4, 5];
        scatter(&mut target, &indices, &values).unwrap();
        assert_eq!(target, [2, 0, 5, 0]);
    }

    #[test]
    fn oob_rejects_whole_batch_without_mutation() {
        let mut target = [0i64; 4];
        let snapshot = target;
        let indices = [0i64, 99, 1];
        let values = [7i64, 8, 9];
        assert_eq!(
            scatter(&mut target, &indices, &values),
            Err(IndexError::IndexOutOfBounds)
        );
        assert_eq!(target, snapshot);

        let source = [1i64, 2, 3];
        let mut out = [0i64; 3];
        assert_eq!(
            gather(&source, &[-1, -5, 0], &mut out),
            Err(IndexError::IndexOutOfBounds)
        );
    }

    #[test]
    fn empty_batches_are_deterministic() {
        let source = [1i64, 2, 3];
        let mut out = [];
        gather(&source, &[], &mut out).unwrap();

        let mut target = [9i64, 8];
        let before = target;
        scatter(&mut target, &[], &[]).unwrap();
        assert_eq!(target, before);
    }
}
