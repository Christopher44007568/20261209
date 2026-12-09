//! Deterministic, allocation-free hashing and probe placement.
//!
//! The summary is meant to be merged across processes and shards.  It therefore
//! does not use `RandomState`: identical keys always produce identical block
//! and bit positions for a fixed configuration.

pub const BLOCK_BITS_MASK: u64 = 511;

const START_DOMAIN: u64 = 0x9e37_79b9_7f4a_7c15;
const STEP_DOMAIN: u64 = 0xbf58_476d_1ce4_e5b9;
const KEY_DOMAIN: u64 = 0x94d0_49bb_1331_11eb;

/// Stafford-style finalizer used by the hash and by the textbook baseline.
#[inline]
pub fn splitmix64(mut value: u64) -> u64 {
    value = value.wrapping_add(0x9e37_79b9_7f4a_7c15);
    value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    value ^ (value >> 31)
}

/// Hash a raw integer key with the summary seed.
#[inline]
pub fn hash_u64(key: u64, seed: u64) -> u64 {
    splitmix64(key ^ seed ^ KEY_DOMAIN)
}

/// Hash a byte key in 8-byte chunks with a padded final chunk.
#[inline]
pub fn hash_bytes(bytes: &[u8], seed: u64) -> u64 {
    let mut state = seed ^ (bytes.len() as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);

    let (chunks, remainder) = bytes.as_chunks::<8>();
    for chunk in chunks {
        state = splitmix64(state ^ u64::from_le_bytes(*chunk));
    }

    if !remainder.is_empty() {
        let mut word = [0u8; 8];
        word[..remainder.len()].copy_from_slice(remainder);
        state = splitmix64(state ^ u64::from_le_bytes(word) ^ (remainder.len() as u64));
    }

    splitmix64(state ^ START_DOMAIN)
}

/// A selected 512-bit cache-line block and the double-hash probe sequence.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Locations {
    pub block: usize,
    start: u64,
    step: u64,
}

impl Locations {
    #[inline]
    pub fn new(fingerprint: u64, block_mask: usize) -> Self {
        let block = (fingerprint as usize) & block_mask;
        let start = splitmix64(fingerprint ^ START_DOMAIN);
        // An odd stride makes the first 512 arithmetic positions distinct.
        let step = splitmix64(fingerprint ^ STEP_DOMAIN) | 1;
        Self { block, start, step }
    }

    /// Bit offset inside the 512-bit block for probe `index` (0-based).
    #[inline]
    pub fn bit_offset(self, index: u32) -> usize {
        let offset = self
            .start
            .wrapping_add((index as u64).wrapping_mul(self.step))
            & BLOCK_BITS_MASK;
        offset as usize
    }
}
