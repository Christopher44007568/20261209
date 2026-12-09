//! Logical stream identity.
//!
//! A [`StreamKey`] names one random stream by *what it is used for*, never by
//! *who computes it*. Worker rank, process id, start time and completion order
//! have no representation here; that is the entire point.

use crate::splitmix::{mix64, mix_words};

/// Domain separator for dropout draws.
pub const DOMAIN_DROPOUT: u64 = 0x4452_4F50_4F55_5400;
/// Domain separator for augmentation draws.
pub const DOMAIN_AUGMENT: u64 = 0x4155_474D_454E_5400;

/// The coordinates of one stochastic training item.
///
/// All fields are logical: `sample` is a dataset index, `step` is the global
/// optimizer step, and `micro` is the micro-batch index within that step.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct StreamKey {
    pub run: u64,
    pub epoch: u32,
    pub step: u32,
    pub micro: u16,
    pub sample: u32,
    pub field: u16,
}

impl StreamKey {
    pub const fn new(run: u64, epoch: u32, step: u32, micro: u16, sample: u32, field: u16) -> Self {
        Self {
            run,
            epoch,
            step,
            micro,
            sample,
            field,
        }
    }

    /// Derive the 64-bit seed for this logical stream.
    ///
    /// `domain` separates unrelated consumers (dropout, augmentation, ...) so
    /// that even identical coordinates never share a stream.
    #[inline]
    pub fn seed(&self, domain: u64) -> u64 {
        let words = [
            domain ^ self.run.rotate_left(7),
            u64::from(self.epoch),
            u64::from(self.step),
            u64::from(self.micro),
            u64::from(self.sample),
            u64::from(self.field),
        ];
        // Fold in `run` a second time so a zero coordinate tuple still has a
        // non-trivial seed.
        mix64(mix_words(&words) ^ self.run.wrapping_mul(0x9E37_79B9_7F4A_7C15))
    }
}

/// Compact canonical identifier of a training item inside a [`Plan`].
///
/// The id is derived from logical coordinates only, so it is stable under any
/// worker partition. [`Plan`]: crate::schedule::Plan
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct TaskId(pub u64);

impl TaskId {
    #[inline]
    pub fn from_parts(epoch: u32, step: u32, micro: u16, sample: u32) -> Self {
        let words = [
            0x5441_534B_4944_0000,
            u64::from(epoch),
            u64::from(step),
            u64::from(micro),
            u64::from(sample),
        ];
        Self(mix_words(&words))
    }

    #[inline]
    pub fn index(self) -> usize {
        self.0 as usize
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn seed_ignores_nothing_logical() {
        let base = StreamKey::new(11, 2, 3, 0, 5, 7);
        let mut variants = Vec::new();
        for k in [
            StreamKey { run: 12, ..base },
            StreamKey { epoch: 3, ..base },
            StreamKey { step: 4, ..base },
            StreamKey { micro: 1, ..base },
            StreamKey { sample: 6, ..base },
            StreamKey { field: 8, ..base },
        ] {
            variants.push(k.seed(DOMAIN_DROPOUT));
        }
        let base_seed = base.seed(DOMAIN_DROPOUT);
        assert!(variants.iter().all(|&s| s != base_seed));
    }

    #[test]
    fn domains_separate_dropout_and_augmentation() {
        let k = StreamKey::new(1, 0, 0, 0, 0, 0);
        assert_ne!(k.seed(DOMAIN_DROPOUT), k.seed(DOMAIN_AUGMENT));
    }

    #[test]
    fn task_id_is_pure() {
        let a = TaskId::from_parts(1, 2, 3, 4);
        let b = TaskId::from_parts(1, 2, 3, 4);
        let c = TaskId::from_parts(1, 2, 3, 5);
        assert_eq!(a, b);
        assert_ne!(a, c);
        assert_eq!(a, a);
    }
}
