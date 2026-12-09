//! A straightforward textbook global Bloom filter used as the performance
//! baseline in the acceptance harness.
//!
//! It uses packed `u64` words, deterministic SplitMix double hashing, and
//! spreads the `probes` positions across the whole bitmap.  The production
//! summary instead keeps all probes in one cache-line block.

use crate::hash::splitmix64;

#[derive(Clone, Debug)]
pub struct TextbookBloom {
    words: Vec<u64>,
    bit_count: usize,
    probes: u32,
    seed: u64,
}

impl TextbookBloom {
    /// Allocate exactly enough words for `bit_count` bits (rounded to 64).
    pub fn with_bit_count(bit_count: usize, probes: u32, seed: u64) -> Self {
        let words = bit_count.div_ceil(64);
        Self {
            words: vec![0; words],
            bit_count: words * 64,
            probes,
            seed,
        }
    }

    #[inline]
    fn hash_pair(&self, key: u64) -> (u64, u64) {
        let first = splitmix64(key ^ self.seed ^ 0x1234_5678_9abc_def0);
        let second = splitmix64(first ^ 0x0f1e_2d3c_4b5a_6978) | 1;
        (first, second)
    }

    #[inline]
    fn position(&self, pair: (u64, u64), probe: u32) -> usize {
        let (first, second) = pair;
        let position = first.wrapping_add((probe as u64).wrapping_mul(second));
        (position % self.bit_count as u64) as usize
    }

    #[inline]
    pub fn insert_u64(&mut self, key: u64) {
        let pair = self.hash_pair(key);
        for probe in 0..self.probes {
            let position = self.position(pair, probe);
            self.words[position >> 6] |= 1u64 << (position & 63);
        }
    }

    #[inline]
    pub fn contains_u64(&self, key: u64) -> bool {
        let pair = self.hash_pair(key);
        (0..self.probes).all(|probe| {
            let position = self.position(pair, probe);
            (self.words[position >> 6] & (1u64 << (position & 63))) != 0
        })
    }

    #[inline]
    pub fn bitmap_bytes(&self) -> usize {
        self.words.len() * 8
    }
}
