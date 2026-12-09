//! Reference implementations used only for the throughput comparison.
//!
//! Both are *correct* (they produce stable randomness for a fixed global
//! schedule) but pay the cost of recreating or replaying a positional stream
//! per item. `randctl`'s keyed, cached controller is the replacement under
//! test.

use crate::augment::{AugmentPlan, AugmentSpec};
use crate::schedule::{Plan, TaskOutcome};
use crate::splitmix::{SplitMix64, GAMMA};

const BASELINE_DOMAIN: u64 = 0x4241_5345_4C49_4E45;

/// One freshly seeded generator per item. This is the straightforward fix for
/// order dependence and is the fairness floor for the benchmark.
#[derive(Clone, Copy, Debug)]
pub struct ReseedBaseline {
    run_seed: u64,
    feature_dim: usize,
    dropout_p: f64,
    augment: AugmentSpec,
}

impl ReseedBaseline {
    pub fn new(plan: &Plan) -> Self {
        Self {
            run_seed: plan.run_seed,
            feature_dim: plan.feature_dim as usize,
            dropout_p: plan.dropout.probability(),
            augment: plan.augment,
        }
    }

    /// O(1) per item, but still re-derives the seed and iterates every draw.
    #[inline]
    pub fn outcome_at(&self, index: usize) -> TaskOutcome {
        let mut rng =
            SplitMix64::new(self.run_seed ^ BASELINE_DOMAIN ^ (index as u64).wrapping_mul(GAMMA));
        draw_outcome(&mut rng, self.feature_dim, self.dropout_p, &self.augment)
    }

    pub fn outcomes(&self, n: usize) -> Vec<TaskOutcome> {
        (0..n).map(|i| self.outcome_at(i)).collect()
    }
}

/// A single global stream addressed by position.
///
/// To reach item `i`, this baseline seeds the global generator and advances
/// `i * draws_per_item` words. It preserves a single logical sequence but
/// costs O(i) per lookup.
#[derive(Clone, Copy, Debug)]
pub struct PositionalBaseline {
    run_seed: u64,
    feature_dim: usize,
    dropout_p: f64,
    augment: AugmentSpec,
}

impl PositionalBaseline {
    pub fn new(plan: &Plan) -> Self {
        Self {
            run_seed: plan.run_seed,
            feature_dim: plan.feature_dim as usize,
            dropout_p: plan.dropout.probability(),
            augment: plan.augment,
        }
    }

    #[inline]
    pub fn outcome_at(&self, index: usize) -> TaskOutcome {
        let mut rng = SplitMix64::new(self.run_seed ^ BASELINE_DOMAIN);
        // Bounded by the caller's plan size; this is intentionally the naive
        // replay path.
        for _ in 0..index.saturating_mul(self.feature_dim + 8) {
            let _ = rng.next_u64();
        }
        draw_outcome(&mut rng, self.feature_dim, self.dropout_p, &self.augment)
    }
}

#[inline]
fn draw_outcome(
    rng: &mut SplitMix64,
    feature_dim: usize,
    dropout_p: f64,
    spec: &AugmentSpec,
) -> TaskOutcome {
    let mut dropout = Vec::with_capacity(feature_dim);
    for _ in 0..feature_dim {
        dropout.push(u8::from(rng.next_f64() < dropout_p));
    }
    let flip_horizontal = rng.next_f64() < spec.flip_horizontal_p;
    let flip_vertical = rng.next_f64() < spec.flip_vertical_p;
    let quarter_turns = if rng.next_f64() < spec.quarter_turn_p {
        1 + rng.next_bounded(3) as u8
    } else {
        0
    };
    let crop_dx = rng.next_bounded((u32::from(spec.max_crop_shift) * 2) + 1) as i16
        - spec.max_crop_shift as i16;
    let crop_dy = rng.next_bounded((u32::from(spec.max_crop_shift) * 2) + 1) as i16
        - spec.max_crop_shift as i16;
    let brightness_ppm =
        rng.next_bounded(spec.brightness_ppm * 2 + 1) as i32 - spec.brightness_ppm as i32;
    let contrast_ppm =
        rng.next_bounded(spec.contrast_ppm * 2 + 1) as i32 - spec.contrast_ppm as i32;
    let noise_ppm = rng.next_bounded(spec.noise_ppm + 1);
    TaskOutcome {
        dropout,
        augment: AugmentPlan {
            flip_horizontal,
            flip_vertical,
            quarter_turns,
            crop_dx,
            crop_dy,
            brightness_ppm,
            contrast_ppm,
            noise_ppm,
        },
    }
}
