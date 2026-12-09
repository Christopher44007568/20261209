//! Per-vector symmetric int8 quantization.
//!
//! Each vector gets one float scale. A value `x` is encoded as
//! `q = round(x / scale)` with `q in [-127, 127]`, so the reconstructed
//! vector is `q * scale`. All-zero vectors get scale 0 and quantize to 0.

/// Quantization parameters for one vector.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QuantParams {
    /// Multiplier applied when dequantizing: `x ~= q * scale`.
    pub scale: f32,
    /// Reciprocal of the scale, cached for the division-free encoder.
    pub inv_scale: f32,
}

impl QuantParams {
    pub const ZERO: QuantParams = QuantParams {
        scale: 0.0,
        inv_scale: 0.0,
    };
}

/// Compute symmetric quantization parameters for a single vector.
#[inline]
pub fn quant_params(vector: &[f32]) -> QuantParams {
    let mut amax = 0.0f32;
    for &x in vector {
        let a = x.abs();
        if a > amax {
            amax = a;
        }
    }
    if !amax.is_finite() || amax == 0.0 {
        return QuantParams::ZERO;
    }
    let scale = amax / 127.0;
    QuantParams {
        scale,
        inv_scale: 1.0 / scale,
    }
}

/// Encode one vector into int8 codes using precomputed parameters.
#[inline]
pub fn quantize_vector(vector: &[f32], params: QuantParams, out: &mut [i8]) {
    debug_assert_eq!(vector.len(), out.len());
    if params.scale == 0.0 {
        for q in out.iter_mut() {
            *q = 0;
        }
        return;
    }
    for (q, &x) in out.iter_mut().zip(vector.iter()) {
        let scaled = x * params.inv_scale;
        // clamp keeps NaN (via cast of out-of-range) from leaking through.
        let clamped = scaled.clamp(-127.0, 127.0);
        *q = (clamped + (if clamped >= 0.0 { 0.5 } else { -0.5 })) as i8;
    }
}

/// Quantize a row-major `[n][dim]` matrix into contiguous int8 codes and
/// one scale per row.
pub fn quantize_batch(
    input: &[f32],
    n: usize,
    dim: usize,
    codes: &mut [i8],
    params: &mut [QuantParams],
) {
    assert_eq!(input.len(), n * dim);
    assert_eq!(codes.len(), n * dim);
    assert_eq!(params.len(), n);
    for (row, (params_row, codes_row)) in params.iter_mut().zip(codes.chunks_mut(dim)).enumerate() {
        let start = row * dim;
        let end = start + dim;
        let p = quant_params(&input[start..end]);
        *params_row = p;
        quantize_vector(&input[start..end], p, codes_row);
    }
}
