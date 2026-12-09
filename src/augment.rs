//! Deterministic data-augmentation plans.
//!
//! Augmentation parameters are represented as integers (fixed-point ppm or
//! pixel offsets). That makes plans cheap to hash, compare and cache, and
//! avoids any platform-dependent floating-point differences in the recorded
//! sequence.

use crate::key::{StreamKey, DOMAIN_AUGMENT};
use crate::splitmix::SplitMix64;

/// Configuration for the built-in augmentation plan generator.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AugmentSpec {
    pub flip_horizontal_p: f64,
    pub flip_vertical_p: f64,
    pub quarter_turn_p: f64,
    pub max_crop_shift: u16,
    /// Symmetric brightness jitter, in parts per million.
    pub brightness_ppm: u32,
    /// Symmetric contrast jitter, in parts per million.
    pub contrast_ppm: u32,
    /// Maximum additive noise, in parts per million.
    pub noise_ppm: u32,
}

impl Default for AugmentSpec {
    fn default() -> Self {
        Self {
            flip_horizontal_p: 0.5,
            flip_vertical_p: 0.0,
            quarter_turn_p: 0.25,
            max_crop_shift: 8,
            brightness_ppm: 100_000,
            contrast_ppm: 100_000,
            noise_ppm: 50_000,
        }
    }
}

impl AugmentSpec {
    pub fn validate(&self) {
        for p in [
            self.flip_horizontal_p,
            self.flip_vertical_p,
            self.quarter_turn_p,
        ] {
            assert!((0.0..=1.0).contains(&p), "probabilities must be in [0, 1]");
        }
        assert!(self.noise_ppm <= 1_000_000, "noise_ppm too large");
        assert!(self.brightness_ppm <= 1_000_000, "brightness_ppm too large");
        assert!(self.contrast_ppm <= 1_000_000, "contrast_ppm too large");
    }
}

/// The exact augmentation decisions for one sample.
///
/// Field order in the struct is also the draw order used by
/// [`AugmentPlan::from_key`]; never reorder it without bumping a stream version.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct AugmentPlan {
    pub flip_horizontal: bool,
    pub flip_vertical: bool,
    /// Clockwise quarter turns in `0..=3`.
    pub quarter_turns: u8,
    pub crop_dx: i16,
    pub crop_dy: i16,
    pub brightness_ppm: i32,
    pub contrast_ppm: i32,
    pub noise_ppm: u32,
}

impl AugmentPlan {
    /// Derive the plan from the logical stream key.
    ///
    /// Draw order (stable contract):
    /// horizontal flip, vertical flip, quarter turns, crop x, crop y,
    /// brightness, contrast, noise.
    pub fn from_key(key: StreamKey, spec: &AugmentSpec) -> Self {
        spec.validate();
        let mut rng = SplitMix64::new(key.seed(DOMAIN_AUGMENT));

        let flip_horizontal = rng.next_f64() < spec.flip_horizontal_p;
        let flip_vertical = rng.next_f64() < spec.flip_vertical_p;
        let quarter_turns = if rng.next_f64() < spec.quarter_turn_p {
            1 + rng.next_bounded(3) as u8
        } else {
            0
        };
        let crop_dx = symmetric(&mut rng, i32::from(spec.max_crop_shift)) as i16;
        let crop_dy = symmetric(&mut rng, i32::from(spec.max_crop_shift)) as i16;
        let brightness_ppm = symmetric(&mut rng, spec.brightness_ppm as i32);
        let contrast_ppm = symmetric(&mut rng, spec.contrast_ppm as i32);
        let noise_ppm = rng.next_bounded(spec.noise_ppm + 1);

        Self {
            flip_horizontal,
            flip_vertical,
            quarter_turns,
            crop_dx,
            crop_dy,
            brightness_ppm,
            contrast_ppm,
            noise_ppm,
        }
    }

    #[inline]
    pub fn brightness_factor(&self) -> f32 {
        1.0 + self.brightness_ppm as f32 / 1_000_000.0
    }

    #[inline]
    pub fn contrast_factor(&self) -> f32 {
        1.0 + self.contrast_ppm as f32 / 1_000_000.0
    }

    #[inline]
    pub fn noise_scale(&self) -> f32 {
        self.noise_ppm as f32 / 1_000_000.0
    }
}

#[inline]
fn symmetric(rng: &mut SplitMix64, max: i32) -> i32 {
    assert!((0..i32::MAX / 2).contains(&max));
    let span = (max as u32) * 2 + 1;
    rng.next_bounded(span) as i32 - max
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plan_is_pure() {
        let key = StreamKey::new(3, 1, 5, 0, 42, 0);
        let spec = AugmentSpec::default();
        assert_eq!(
            AugmentPlan::from_key(key, &spec),
            AugmentPlan::from_key(key, &spec)
        );
    }

    #[test]
    fn plan_changes_with_sample() {
        let spec = AugmentSpec::default();
        let a = AugmentPlan::from_key(StreamKey::new(3, 1, 5, 0, 42, 0), &spec);
        let b = AugmentPlan::from_key(StreamKey::new(3, 1, 5, 0, 43, 0), &spec);
        assert_ne!(a, b);
    }

    #[test]
    fn ranges_are_respected() {
        let spec = AugmentSpec::default();
        for sample in 0..1000 {
            let plan = AugmentPlan::from_key(StreamKey::new(0, 0, 0, 0, sample, 0), &spec);
            assert!(plan.quarter_turns < 4);
            assert!(plan.crop_dx.abs() <= spec.max_crop_shift as i16);
            assert!(plan.crop_dy.abs() <= spec.max_crop_shift as i16);
            assert!(plan.brightness_ppm.abs() <= spec.brightness_ppm as i32);
            assert!(plan.contrast_ppm.abs() <= spec.contrast_ppm as i32);
            assert!(plan.noise_ppm <= spec.noise_ppm);
        }
    }
}
