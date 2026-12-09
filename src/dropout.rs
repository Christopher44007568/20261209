//! Deterministic dropout masks.

use crate::key::{StreamKey, DOMAIN_DROPOUT};
use crate::splitmix::SplitMix64;

/// Dropout configuration. `drop_probability` is the chance that an element is
/// zeroed.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DropoutSpec {
    drop_probability: f64,
}

impl DropoutSpec {
    pub fn new(drop_probability: f64) -> Self {
        assert!(
            (0.0..=1.0).contains(&drop_probability),
            "drop probability must be in [0, 1]"
        );
        Self { drop_probability }
    }

    pub fn keep_probability(drop_probability: f64) -> Self {
        let keep = drop_probability;
        assert!(
            (0.0..=1.0).contains(&keep),
            "keep probability must be in [0, 1]"
        );
        Self::new(1.0 - keep)
    }

    #[inline]
    pub fn probability(&self) -> f64 {
        self.drop_probability
    }
}

impl Default for DropoutSpec {
    fn default() -> Self {
        Self::new(0.1)
    }
}

/// Build a byte mask (`1 = dropped`) for `len` elements.
///
/// The mask is a pure function of `(key, len, spec)`. Two workers executing
/// the same logical item get byte-identical masks even when they start at
/// different times or operate on different worker counts.
pub fn dropout_mask(key: StreamKey, len: usize, spec: &DropoutSpec) -> Vec<u8> {
    let p = spec.probability();
    if p == 0.0 {
        return vec![0u8; len];
    }
    if p >= 1.0 {
        return vec![1u8; len];
    }
    let mut rng = SplitMix64::new(key.seed(DOMAIN_DROPOUT));
    let mut mask = Vec::with_capacity(len);
    for _ in 0..len {
        mask.push(u8::from(rng.next_f64() < p));
    }
    mask
}

/// Bit-packed variant: bit `i` of word `i / 64` is set when element `i` is
/// dropped. Uses eight times less memory than [`dropout_mask`] and is the form
/// stored by the plan cache.
pub fn dropout_mask_bits(key: StreamKey, len: usize, spec: &DropoutSpec) -> Vec<u64> {
    let p = spec.probability();
    let mut words = vec![0u64; len.div_ceil(64)];
    if p == 0.0 {
        return words;
    }
    if p >= 1.0 {
        for (i, word) in words.iter_mut().enumerate() {
            let remaining = len - i * 64;
            *word = if remaining >= 64 {
                u64::MAX
            } else {
                (1u64 << remaining) - 1
            };
        }
        return words;
    }
    let mut rng = SplitMix64::new(key.seed(DOMAIN_DROPOUT));
    for i in 0..len {
        if rng.next_f64() < p {
            words[i / 64] |= 1u64 << (i % 64);
        }
    }
    words
}

/// Count of dropped elements in a bit-packed mask.
pub fn bits_set(words: &[u64], len: usize) -> usize {
    let full = len / 64;
    let tail = len % 64;
    let mut n: usize = words[..full].iter().map(|w| w.count_ones() as usize).sum();
    if tail != 0 {
        n += (words[full] & ((1u64 << tail) - 1)).count_ones() as usize;
    }
    n
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn same_key_same_mask() {
        let key = StreamKey::new(1, 2, 3, 0, 9, 0);
        let spec = DropoutSpec::new(0.25);
        assert_eq!(dropout_mask(key, 128, &spec), dropout_mask(key, 128, &spec));
    }

    #[test]
    fn different_keys_differ() {
        let a = StreamKey::new(1, 2, 3, 0, 9, 0);
        let b = StreamKey::new(1, 2, 3, 0, 10, 0);
        let spec = DropoutSpec::new(0.25);
        assert_ne!(dropout_mask(a, 256, &spec), dropout_mask(b, 256, &spec));
    }

    #[test]
    fn zero_and_full_probability() {
        let key = StreamKey::new(0, 0, 0, 0, 0, 0);
        assert!(dropout_mask(key, 32, &DropoutSpec::new(0.0))
            .iter()
            .all(|&b| b == 0));
        assert!(dropout_mask(key, 32, &DropoutSpec::new(1.0))
            .iter()
            .all(|&b| b == 1));
    }

    #[test]
    fn byte_and_bit_masks_agree() {
        let spec = DropoutSpec::new(0.3);
        for sample in 0..64 {
            let key = StreamKey::new(4, 0, 7, 1, sample, 0);
            let bytes = dropout_mask(key, 257, &spec);
            let bits = dropout_mask_bits(key, 257, &spec);
            for (i, &b) in bytes.iter().enumerate() {
                assert_eq!(
                    b,
                    ((bits[i / 64] >> (i % 64)) & 1) as u8,
                    "sample {sample} bit {i}"
                );
            }
            assert_eq!(
                bits_set(&bits, 257),
                bytes.iter().map(|&b| b as usize).sum::<usize>()
            );
        }
    }
}
