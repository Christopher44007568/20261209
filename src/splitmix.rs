//! SplitMix64: a tiny, fast, counter-friendly 64-bit generator.
//!
//! SplitMix64 is chosen because it has no setup cost beyond one seed word and
//! exposes a pure function from `(seed, draw_index)` to an output word. That
//! lets us give every logical training item its own stream and random-access
//! any position without replaying earlier draws.

/// The SplitMix64 golden-ratio increment.
pub const GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;

/// Avalanche finalizer used by SplitMix64 and by our key derivation.
#[inline]
pub fn mix64(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Combine an arbitrary sequence of key words into one 64-bit seed.
///
/// This is used only at key-derivation time (once per logical stream), not on
/// the hot path of every random value.
#[inline]
pub fn mix_words(words: &[u64]) -> u64 {
    let mut h = 0x243F_6A88_85A3_08D3;
    for &w in words {
        h = mix64(h ^ w).wrapping_add(GAMMA);
        h = h.rotate_left(27);
    }
    mix64(h)
}

/// Stateful view of one logical stream.
///
/// The generator is cheap to construct (one word) and `Copy`, so a worker can
/// create one per task instead of keeping a shared RNG that would make results
/// depend on execution order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    #[inline]
    pub fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    /// The current raw state. Advancing it deterministically identifies a
    /// stream position, which makes partial checkpointing possible.
    #[inline]
    pub fn state(&self) -> u64 {
        self.state
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(GAMMA);
        mix64(self.state)
    }

    /// Uniform value in `[0, 1)` with 53 bits of precision.
    #[inline]
    pub fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
    }

    /// Uniform value in `[0, bound)`, unbiased via rejection.
    #[inline]
    pub fn next_bounded(&mut self, bound: u32) -> u32 {
        assert!(bound > 0, "bound must be positive");
        let bound = u64::from(bound);
        let zone = u64::MAX - (u64::MAX % bound);
        loop {
            let v = self.next_u64();
            if v < zone {
                return (v % bound) as u32;
            }
        }
    }

    #[inline]
    pub fn next_bool(&mut self, probability: f64) -> bool {
        debug_assert!((0.0..=1.0).contains(&probability));
        self.next_f64() < probability
    }

    /// Fill `out` with raw words. Useful for bulk mask generation.
    pub fn fill_u64(&mut self, out: &mut [u64]) {
        for word in out {
            *word = self.next_u64();
        }
    }
}

impl Iterator for SplitMix64 {
    type Item = u64;

    #[inline]
    fn next(&mut self) -> Option<u64> {
        Some(self.next_u64())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn known_sequence_is_stable() {
        let mut rng = SplitMix64::new(0);
        let got: Vec<u64> = (0..4).map(|_| rng.next_u64()).collect();
        assert_eq!(
            got,
            vec![
                0xE220_A839_7B1D_CDAF,
                0x6E78_9E6A_A1B9_65F4,
                0x06C4_5D18_8009_454F,
                0xF88B_B8A8_724C_81EC,
            ]
        );
    }

    #[test]
    fn f64_stays_in_unit_interval() {
        let mut rng = SplitMix64::new(7);
        for _ in 0..10_000 {
            let v = rng.next_f64();
            assert!((0.0..1.0).contains(&v), "{v}");
        }
    }

    #[test]
    fn bounded_is_in_range() {
        let mut rng = SplitMix64::new(9);
        for _ in 0..10_000 {
            assert!(rng.next_bounded(7) < 7);
        }
    }
}
