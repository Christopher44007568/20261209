//! Standalone benchmark/verification driver.
//!
//! Usage: bench [N] [DIM] [CHUNK] [WORKERS]

use rust_qdot::{batch_quantized_dot, working_set_bytes, DEFAULT_CHUNK, DEFAULT_WORKERS};
use std::time::Instant;

fn splitmix(seed: u64) -> impl FnMut() -> f32 {
    let mut state = seed;
    move || {
        state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        (z >> 11) as f32 / (1u64 << 53) as f32 - 1.0
    }
}

fn main() {
    let n: usize = std::env::args()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(10_000);
    let dim: usize = std::env::args()
        .nth(2)
        .and_then(|s| s.parse().ok())
        .unwrap_or(256);
    let chunk: usize = std::env::args()
        .nth(3)
        .and_then(|s| s.parse().ok())
        .unwrap_or(DEFAULT_CHUNK);
    let workers: usize = std::env::args()
        .nth(4)
        .and_then(|s| s.parse().ok())
        .unwrap_or(DEFAULT_WORKERS);

    let mut gen = splitmix(0x2026_1209);
    let a: Vec<f32> = (0..n * dim).map(|_| gen()).collect();
    let b: Vec<f32> = (0..n * dim).map(|_| gen()).collect();
    let mut out = vec![0.0f32; n];

    // Warm-up run so page faults and code patching do not enter the timing.
    batch_quantized_dot(&a, &b, n, dim, chunk, workers, &mut out).unwrap();

    let start = Instant::now();
    batch_quantized_dot(&a, &b, n, dim, chunk, workers, &mut out).unwrap();
    let elapsed = start.elapsed();

    let mut max_rel = 0.0f64;
    for (row, result) in out.iter().enumerate() {
        let base = row * dim;
        let reference: f64 = a[base..base + dim]
            .iter()
            .zip(&b[base..base + dim])
            .map(|(x, y)| *x as f64 * *y as f64)
            .sum();
        let rel = (*result as f64 - reference).abs() / reference.abs().max(1e-3);
        max_rel = max_rel.max(rel);
    }

    let scratch = working_set_bytes(workers, chunk, dim);
    println!("n={n} dim={dim} chunk={chunk} workers={workers}");
    println!(
        "elapsed: {:.3} ms (budget 30 ms)",
        elapsed.as_secs_f64() * 1e3
    );
    println!("max relative error: {:.4}% (budget 1%)", max_rel * 100.0);
    println!(
        "per-chunk scratch: {:.2} MiB (budget 64 MiB)",
        scratch as f64 / 1048576.0
    );
    assert!(
        elapsed.as_secs_f64() * 1e3 <= 30.0,
        "latency budget exceeded"
    );
    assert!(max_rel <= 0.01, "accuracy budget exceeded");
    assert!(scratch <= 64 * 1024 * 1024, "working-set budget exceeded");
    println!("ALL BUDGETS PASSED");
}
