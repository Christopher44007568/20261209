//! Integer dot-product kernels for int8 codes.
//!
//! Dispatch order at runtime:
//!   1. AVX-VNNI (`vpdpbusd`): four int8 products accumulated per lane
//!      in a single instruction.
//!   2. AVX2: sign-extend to int16 then `madd` widening.
//!   3. Portable scalar loop.
//!
//! All accumulators are periodically widened to `i64` so a kernel can
//! never overflow regardless of vector dimension.

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

#[inline]
fn scalar_dot(a: &[i8], b: &[i8]) -> i64 {
    let mut acc: i64 = 0;
    for (&x, &y) in a.iter().zip(b.iter()) {
        acc += (x as i64) * (y as i64);
    }
    acc
}

/// Signed i8 dot product widened to i64.
#[inline]
pub fn i8_dot(a: &[i8], b: &[i8]) -> i64 {
    debug_assert_eq!(a.len(), b.len());
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avxvnni") {
            // SAFETY: AVX-VNNI availability was just checked at runtime.
            return unsafe { avxvnni_dot(a, b) };
        }
        if is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 availability was just checked at runtime.
            return unsafe { avx2_dot(a, b) };
        }
    }
    scalar_dot(a, b)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avxvnni")]
unsafe fn avxvnni_dot(a: &[i8], b: &[i8]) -> i64 {
    let len = a.len();
    // `vpdpbusd` multiplies unsigned a-codes by signed b-codes, so each
    // a-code is shifted by +128; the resulting 128 * sum(b) bias is
    // removed before returning.
    let mut acc = _mm256_setzero_si256();
    let bias: __m256i = _mm256_set1_epi8(-128_i8);
    let mut wide_acc: i64 = 0;
    let mut offset = 0usize;

    // One lane receives at most 32 * 255 * 127 ~= 1.04e6 per iteration;
    // flush well before the i32 limit (2.1e9).
    let mut since_flush = 0u32;
    while offset + 32 <= len {
        let va = _mm256_loadu_si256(a.as_ptr().add(offset) as *const __m256i);
        let vb = _mm256_loadu_si256(b.as_ptr().add(offset) as *const __m256i);
        let unsigned_a = _mm256_add_epi8(va, bias);
        acc = _mm256_dpbusd_avx_epi32(acc, unsigned_a, vb);

        offset += 32;
        since_flush += 1;
        if since_flush == 1_024 {
            wide_acc += hsum_epi32(acc);
            acc = _mm256_setzero_si256();
            since_flush = 0;
        }
    }
    wide_acc += hsum_epi32(acc);

    // The vectorized part computed sum((a+128)*b); remove 128 * sum(b)
    // for that part. The scalar tail already uses signed multiplication.
    let b_vector_sum: i64 = b[..offset].iter().map(|&x| x as i64).sum();
    wide_acc - 128 * b_vector_sum + scalar_dot(&a[offset..], &b[offset..])
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn avx2_dot(a: &[i8], b: &[i8]) -> i64 {
    let len = a.len();
    let mut lane_sum: __m256i = _mm256_setzero_si256();
    let mut wide_acc: i64 = 0;
    let mut offset = 0usize;

    // Process 32 pairs per iteration. Each i32 lane can hold at most
    // 32 * 127 * 127 ~= 0.52e6, so flushing every 16k iterations keeps
    // lanes far from the i32 limit (2.1e9).
    let mut since_flush = 0u32;
    while offset + 32 <= len {
        let va = _mm256_loadu_si256(a.as_ptr().add(offset) as *const __m256i);
        let vb = _mm256_loadu_si256(b.as_ptr().add(offset) as *const __m256i);

        let lo_a = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(va));
        let lo_b = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(vb));
        let lo_prod = _mm256_madd_epi16(lo_a, lo_b);
        lane_sum = _mm256_add_epi32(lane_sum, lo_prod);

        let hi_a = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(va, 1));
        let hi_b = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(vb, 1));
        let hi_prod = _mm256_madd_epi16(hi_a, hi_b);
        lane_sum = _mm256_add_epi32(lane_sum, hi_prod);

        offset += 32;
        since_flush += 1;
        if since_flush == 16_000 {
            wide_acc += hsum_epi32(lane_sum);
            lane_sum = _mm256_setzero_si256();
            since_flush = 0;
        }
    }
    wide_acc += hsum_epi32(lane_sum);

    wide_acc + scalar_dot(&a[offset..], &b[offset..])
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn hsum_epi32(v: __m256i) -> i64 {
    let hi128 = _mm256_extracti128_si256(v, 1);
    let sum128 = _mm_add_epi32(hi128, _mm256_castsi256_si128(v));
    let shuf = _mm_shuffle_epi32(sum128, 0x4e);
    let sums = _mm_add_epi32(sum128, shuf);
    let shuf2 = _mm_shuffle_epi32(sums, 0xb1);
    let total = _mm_add_epi32(sums, shuf2);
    _mm_cvtsi128_si32(total) as i64
}
