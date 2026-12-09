//! Native throughput benchmark: 1,000,000 gather/scatter operations.
//!
//! Run with `cargo run --release --bin indexio-bench`.

use rust_indexio::core::{gather, scatter};
use std::time::Instant;

const MILLION: usize = 1_000_000;

/// Deterministic splitmix64 pseudo-random generator so runs are reproducible.
struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn in_range(&mut self, n: i64) -> i64 {
        (self.next_u64() % (2 * n as u64)) as i64 - n
    }
}

fn timed<F: FnMut()>(label: &str, mut run: F) {
    run();
    let mut best = u128::MAX;
    for _ in 0..7 {
        let start = Instant::now();
        run();
        best = best.min(start.elapsed().as_micros());
    }
    let millis = best as f64 / 1000.0;
    println!("{:<28} best={:8.3} ms over 7 runs", label, millis);
}

fn main() {
    let mut rng = SplitMix64(20261209);
    let source: Vec<i64> = (0..MILLION as i64).map(|i| i % 10_000).collect();
    let indices: Vec<i64> = (0..MILLION).map(|_| rng.in_range(MILLION as i64)).collect();
    let values: Vec<i64> = (0..MILLION as i64).map(|i| i - 500_000).collect();

    timed("gather i64 x1,000,000", || {
        let mut out = vec![0i64; MILLION];
        gather(&source, &indices, &mut out).expect("valid indices");
        std::hint::black_box(&out);
    });

    timed("scatter i64 x1,000,000", || {
        let mut target = vec![0i64; MILLION];
        scatter(&mut target, &indices, &values).expect("valid indices");
        std::hint::black_box(&target);
    });

    let hot = vec![0i64; MILLION];
    timed("scatter all-duplicates x1,000,000", || {
        let mut target = vec![0i64; MILLION];
        scatter(&mut target, &hot, &values).expect("valid indices");
        std::hint::black_box(&target);
    });

    // Deterministic spot checks of semantics inside the bench binary.
    let mut small = [0i64; 4];
    scatter(&mut small, &[2, 0, 2, -2, 2], &[1, 2, 3, 4, 5]).unwrap();
    assert_eq!(small, [2, 0, 5, 0]);
    let mut picked = [0i64; 4];
    gather(&[10, 20, 30, 40], &[0, -1, 2, 0], &mut picked).unwrap();
    assert_eq!(picked, [10, 40, 30, 10]);
    println!("semantic spot checks passed");
}
