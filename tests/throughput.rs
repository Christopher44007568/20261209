//! Timing test for the 1.5x acceptance gate.
//!
//! Run explicitly in release mode:
//!   cargo test --release --test throughput -- --ignored --nocapture
//!
//! It is ignored by default so ordinary debug-mode test runs stay fast and
//! timing-independent.

use std::hint::black_box;
use std::time::{Duration, Instant};

use randctl::augment::AugmentSpec;
use randctl::baseline::ReseedBaseline;
use randctl::cache::PlanCache;
use randctl::dropout::DropoutSpec;
use randctl::schedule::TaskOutcome;
use randctl::Plan;

fn checksum(o: &TaskOutcome) -> u64 {
    let mut h = o.dropout.len() as u64;
    for &b in &o.dropout {
        h = h.wrapping_mul(31).wrapping_add(u64::from(b));
    }
    h ^ (o.augment.brightness_ppm as u64)
        ^ (o.augment.contrast_ppm as u64)
        ^ u64::from(o.augment.noise_ppm)
}

fn best_of<F: FnMut() -> u64>(reps: usize, mut f: F) -> Duration {
    let mut best = Duration::MAX;
    for _ in 0..reps {
        let start = Instant::now();
        black_box(f());
        let elapsed = start.elapsed();
        if elapsed < best {
            best = elapsed;
        }
    }
    best
}

#[test]
#[ignore = "timing test; run with cargo test --release -- --ignored"]
fn cached_replay_is_at_least_1_5x_reseed_baseline() {
    let mut plan = Plan::new(0xBEEF, 2048);
    plan.batch_size = 1;
    plan.micro_batches = 1;
    plan.feature_dim = 32;
    plan.dropout = DropoutSpec::new(0.15);
    plan.augment = AugmentSpec::default();
    let n = plan.item_count();
    let passes = 3;

    let baseline = ReseedBaseline::new(&plan);
    let cache = PlanCache::build(&plan);
    let _ = black_box(cache.get(0).dropout.len());

    let baseline_time = best_of(3, || {
        let mut acc = 0u64;
        for _ in 0..passes {
            for o in baseline.outcomes(n) {
                acc ^= checksum(&o);
            }
        }
        acc
    });

    let cache_time = best_of(3, || {
        let mut acc = 0u64;
        for _ in 0..passes {
            for i in 0..n {
                acc ^= checksum(cache.get(i));
            }
        }
        acc
    });

    let base_rate = (n * passes) as f64 / baseline_time.as_secs_f64();
    let cache_rate = (n * passes) as f64 / cache_time.as_secs_f64();
    let ratio = cache_rate / base_rate;
    println!("baseline={base_rate:.0} items/s cached={cache_rate:.0} items/s ratio={ratio:.2}x");
    assert!(ratio >= 1.5, "throughput ratio {ratio:.2} < 1.5");
}
