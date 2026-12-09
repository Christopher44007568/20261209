//! Rust backend for batched quantized dot products, callable from Python
//! through a plain C ABI (see the `qdot` package for the ctypes wrapper).

pub mod batch;
pub mod dot;
pub mod quantize;

pub use batch::{
    batch_quantized_dot, worker_working_set_bytes, working_set_bytes, QdotError, DEFAULT_CHUNK,
    DEFAULT_WORKERS,
};
pub use dot::i8_dot;
pub use quantize::{quant_params, quantize_batch, quantize_vector, QuantParams};

/// C ABI: batched quantized dot product over row-major f32 matrices.
///
/// Returns 0 on success and a non-zero `QdotError` code otherwise.
///
/// # Safety
/// `a` and `b` must point to `n * dim` readable f32 values and `out` to
/// `n` writable f32 values.
#[no_mangle]
pub unsafe extern "C" fn qdot_batch_f32(
    a: *const f32,
    b: *const f32,
    n: usize,
    dim: usize,
    chunk: usize,
    workers: usize,
    out: *mut f32,
) -> i32 {
    if a.is_null() || b.is_null() || out.is_null() {
        return QdotError::NullPointer as i32;
    }
    if dim == 0 {
        return QdotError::InvalidDim as i32;
    }
    let a = core::slice::from_raw_parts(a, n.saturating_mul(dim));
    let b = core::slice::from_raw_parts(b, n.saturating_mul(dim));
    let out = core::slice::from_raw_parts_mut(out, n);
    let effective_chunk = if chunk == 0 { DEFAULT_CHUNK } else { chunk };
    let effective_workers = if workers == 0 {
        DEFAULT_WORKERS
    } else {
        workers
    };
    match batch_quantized_dot(a, b, n, dim, effective_chunk, effective_workers, out) {
        Ok(()) => QdotError::Ok as i32,
        Err(e) => e as i32,
    }
}

/// C ABI: report the per-chunk scratch working set in bytes.
#[no_mangle]
pub extern "C" fn qdot_working_set_bytes(workers: usize, chunk: usize, dim: usize) -> u64 {
    let effective_workers = if workers == 0 {
        DEFAULT_WORKERS
    } else {
        workers
    };
    working_set_bytes(effective_workers, chunk, dim) as u64
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reference_dot(a: &[f32], b: &[f32]) -> f64 {
        a.iter().zip(b).map(|(x, y)| *x as f64 * *y as f64).sum()
    }

    #[test]
    fn quantization_roundtrip_bounds() {
        let v: Vec<f32> = (0..256).map(|i| ((i as f32) - 128.0) * 0.25).collect();
        let p = quant_params(&v);
        let mut codes = vec![0i8; v.len()];
        quantize_vector(&v, p, &mut codes);
        assert!(codes.iter().all(|q| (-127..=127).contains(q)));
        let max_rel = v
            .iter()
            .zip(codes)
            .map(|(x, q)| ((q as f32 * p.scale) - x).abs() / x.abs().max(1e-6))
            .fold(0.0f32, f32::max);
        assert!(max_rel < 0.02, "max relative element error {max_rel}");
    }

    #[test]
    fn zero_vectors_produce_zero() {
        let n = 4;
        let dim = 16;
        let a = vec![0.0f32; n * dim];
        let b: Vec<f32> = (0..n * dim).map(|i| i as f32 - 30.0).collect();
        let mut out = vec![-1.0f32; n];
        batch_quantized_dot(&a, &b, n, dim, DEFAULT_CHUNK, 1, &mut out).unwrap();
        assert!(out.iter().all(|x| *x == 0.0));
    }

    #[test]
    fn batch_matches_reference_within_one_percent() {
        let n = 256;
        let dim = 128;
        let mut state = 0x1234_5678_9abc_def0u64;
        let mut next = || {
            state = state.wrapping_add(0x9e37_79b9_7f4a_7c15).rotate_left(7)
                ^ state.wrapping_mul(0xbf58_476d_1ce4_e5b9);
            ((state >> 11) as f32 / (1u64 << 53) as f32) - 1.0
        };
        let a: Vec<f32> = (0..n * dim).map(|_| next()).collect();
        let b: Vec<f32> = (0..n * dim).map(|_| next()).collect();
        let mut out = vec![0.0f32; n];
        batch_quantized_dot(&a, &b, n, dim, 37, 1, &mut out).unwrap();
        for (row, result) in out.iter().enumerate() {
            let start = row * dim;
            let reference = reference_dot(&a[start..start + dim], &b[start..start + dim]);
            let got = *result as f64;
            let denom = reference.abs().max(1e-3);
            let rel = (got - reference).abs() / denom;
            assert!(rel <= 0.01, "row {row}: rel error {rel}");
        }
    }

    #[test]
    fn invalid_inputs_are_rejected() {
        let a = vec![1.0f32; 8];
        let b = vec![1.0f32; 8];
        let mut out = vec![0.0f32; 2];
        assert_eq!(
            batch_quantized_dot(&a, &b, 2, 0, DEFAULT_CHUNK, 1, &mut out),
            Err(QdotError::InvalidDim)
        );
        assert_eq!(
            batch_quantized_dot(&a[..4], &b, 2, 4, DEFAULT_CHUNK, 1, &mut out),
            Err(QdotError::InvalidCount)
        );
    }
}
