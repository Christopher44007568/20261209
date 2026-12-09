//! Batched quantized dot products.
//!
//! Rows are processed in fixed-size chunks so the temporary working set
//! (int8 codes, scales, outputs) stays bounded independently of the total
//! number of vector pairs.

use crate::dot::i8_dot;
use crate::quantize::{quantize_batch, QuantParams};
use std::thread;

/// Number of vector pairs handled per chunk. At the largest supported
/// dimension (1024) one chunk needs roughly 2.3 MB of scratch buffers.
pub const DEFAULT_CHUNK: usize = 1024;

/// Default worker count; small inputs run on the calling thread instead.
pub const DEFAULT_WORKERS: usize = 4;

/// Reasons a batch call can be rejected.
#[repr(i32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QdotError {
    Ok = 0,
    NullPointer = 1,
    InvalidDim = 2,
    InvalidCount = 3,
}

/// Upper bound (in bytes) on one worker's per-chunk scratch buffers.
///
/// Counted memory: int8 codes for both operands, one f32 scale per row
/// per operand, and the f32 output vector.
pub fn worker_working_set_bytes(chunk: usize, dim: usize) -> usize {
    chunk * dim * 2 + chunk * 2 * core::mem::size_of::<f32>() + chunk * core::mem::size_of::<f32>()
}

/// Total scratch across all worker threads, which is the bounded working
/// set reported to callers.
pub fn working_set_bytes(workers: usize, chunk: usize, dim: usize) -> usize {
    worker_working_set_bytes(chunk, dim) * workers.max(1)
}

fn resolve_workers(workers: usize, n: usize) -> usize {
    let available = thread::available_parallelism()
        .map(|v| v.get())
        .unwrap_or(1);
    workers.clamp(1, available).min(n).max(1)
}

/// Quantize each pair of rows, compute int8 dot products and dequantize
/// the results into `out` (length `n`), using f32 accumulation.
pub fn batch_quantized_dot(
    a: &[f32],
    b: &[f32],
    n: usize,
    dim: usize,
    chunk_in: usize,
    workers_in: usize,
    out: &mut [f32],
) -> Result<(), QdotError> {
    if dim == 0 {
        return Err(QdotError::InvalidDim);
    }
    if n == 0 {
        return Ok(());
    }
    if a.len() != n * dim || b.len() != n * dim || out.len() != n {
        return Err(QdotError::InvalidCount);
    }
    let chunk = chunk_in.min(n).max(1);
    let workers = resolve_workers(workers_in, n);
    if workers == 1 {
        return run_worker(a, b, dim, chunk, 0, n, out);
    }

    let rows_per_worker = n.div_ceil(workers);
    thread::scope(|scope| {
        let mut handles = Vec::with_capacity(workers);
        let mut remaining = out;
        for worker in 0..workers {
            let first = worker * rows_per_worker;
            if first >= n {
                break;
            }
            let last = (first + rows_per_worker).min(n);
            let (target, rest) = remaining.split_at_mut(last - first);
            remaining = rest;
            handles.push(scope.spawn(move || run_worker(a, b, dim, chunk, first, last, target)));
        }
        for handle in handles {
            handle.join().expect("qdot worker panicked")?;
        }
        Ok(())
    })
}

/// Process rows `[first, last)` on one thread, reusing fixed-size scratch.
fn run_worker(
    a: &[f32],
    b: &[f32],
    dim: usize,
    chunk: usize,
    first: usize,
    last: usize,
    out: &mut [f32],
) -> Result<(), QdotError> {
    let mut codes_a = vec![0i8; chunk * dim];
    let mut codes_b = vec![0i8; chunk * dim];
    let mut params_a = vec![QuantParams::ZERO; chunk];
    let mut params_b = vec![QuantParams::ZERO; chunk];

    let mut cursor = first;
    while cursor < last {
        let rows = (last - cursor).min(chunk);
        let base = cursor * dim;
        let span = rows * dim;
        let ca = &mut codes_a[..span];
        let cb = &mut codes_b[..span];
        let pa = &mut params_a[..rows];
        let pb = &mut params_b[..rows];

        quantize_batch(&a[base..base + span], rows, dim, ca, pa);
        quantize_batch(&b[base..base + span], rows, dim, cb, pb);

        let out_window = &mut out[(cursor - first)..(cursor - first) + rows];
        for (row, out_value) in out_window.iter_mut().enumerate() {
            let start = row * dim;
            let end = start + dim;
            let int_dot = i8_dot(&ca[start..end], &cb[start..end]);
            *out_value = int_dot as f32 * pa[row].scale * pb[row].scale;
        }
        cursor += rows;
    }
    Ok(())
}
