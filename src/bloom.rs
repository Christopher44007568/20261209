//! Mergeable blocked Bloom membership summary.
//!
//! Every key is mapped to one 512-bit cache-line block.  All `probes` bits
//! are set inside that block, so a scalar query touches one cache line.
//! Summaries with the same [`SummaryConfig`] merge by word-wise bitwise OR;
//! OR is commutative, associative, and idempotent.

use crate::hash::{self, Locations};
use core::fmt;

pub const BLOCK_BITS: usize = 512;
pub const BLOCK_BYTES: usize = 64;
pub const WORDS_PER_BLOCK: usize = 8;
pub const DEFAULT_PROBES: u32 = 7;
pub const MAX_PROBES: u32 = 32;
/// Design load used by [`SummaryConfig::for_capacity`]: 48 keys per 512-bit
/// block with seven probes gives a conservative FPR below 1%.
pub const DESIGN_ELEMENTS_PER_BLOCK: usize = 48;
pub const DEFAULT_SEED: u64 = 0x2026_1209_0052_0052;

const MAGIC: &[u8; 4] = b"MBLS";
const FORMAT_VERSION: u8 = 1;
pub const HEADER_LEN: usize = 64;
const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

/// One 64-byte, cache-line-aligned Bloom block.
#[repr(align(64))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CacheLineBlock {
    words: [u64; WORDS_PER_BLOCK],
}

impl Default for CacheLineBlock {
    #[inline]
    fn default() -> Self {
        Self {
            words: [0; WORDS_PER_BLOCK],
        }
    }
}

impl CacheLineBlock {
    #[inline]
    fn set_bit(&mut self, offset: usize) {
        self.words[offset >> 6] |= 1u64 << (offset & 63);
    }

    #[inline]
    fn has_bit(&self, offset: usize) -> bool {
        (self.words[offset >> 6] & (1u64 << (offset & 63))) != 0
    }

    #[inline]
    fn or_assign(&mut self, other: &Self) {
        for (dst, src) in self.words.iter_mut().zip(other.words.iter()) {
            *dst |= *src;
        }
    }

    #[inline]
    pub fn words(&self) -> &[u64; WORDS_PER_BLOCK] {
        &self.words
    }

    #[inline]
    pub fn count_ones(&self) -> u64 {
        self.words.iter().map(|word| word.count_ones() as u64).sum()
    }
}

/// Immutable construction and compatibility parameters.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SummaryConfig {
    pub block_count: usize,
    pub probes: u32,
    pub seed: u64,
}

impl SummaryConfig {
    /// Choose a power-of-two block count for `expected_items` at the design
    /// load.  The returned bitmap size is fixed for the summary lifetime.
    pub fn for_capacity(
        expected_items: usize,
        probes: u32,
        seed: u64,
    ) -> Result<Self, SummaryError> {
        if probes == 0 || probes > MAX_PROBES {
            return Err(SummaryError::InvalidProbes(probes));
        }
        let raw_blocks = expected_items.div_ceil(DESIGN_ELEMENTS_PER_BLOCK).max(1);
        let block_count = raw_blocks
            .checked_next_power_of_two()
            .ok_or(SummaryError::BlockCountOverflow(raw_blocks))?;
        block_count
            .checked_mul(BLOCK_BYTES)
            .ok_or(SummaryError::MemoryLimitExceeded {
                required_bytes: usize::MAX,
                limit_bytes: usize::MAX,
            })?;
        Ok(Self {
            block_count,
            probes,
            seed,
        })
    }

    /// Like [`Self::for_capacity`], but reject a configuration whose fixed
    /// bitmap would exceed `memory_limit_bytes`.
    pub fn with_memory_limit(
        expected_items: usize,
        memory_limit_bytes: usize,
        probes: u32,
        seed: u64,
    ) -> Result<Self, SummaryError> {
        let config = Self::for_capacity(expected_items, probes, seed)?;
        let required = config.memory_bytes();
        if required > memory_limit_bytes {
            return Err(SummaryError::MemoryLimitExceeded {
                required_bytes: required,
                limit_bytes: memory_limit_bytes,
            });
        }
        Ok(config)
    }

    /// Build an explicit power-of-two block configuration for a fixed memory
    /// budget.  `memory_bytes` must be at least one 64-byte block.
    pub fn fixed_memory(memory_bytes: usize, probes: u32, seed: u64) -> Result<Self, SummaryError> {
        if probes == 0 || probes > MAX_PROBES {
            return Err(SummaryError::InvalidProbes(probes));
        }
        if memory_bytes < BLOCK_BYTES {
            return Err(SummaryError::MemoryLimitExceeded {
                required_bytes: BLOCK_BYTES,
                limit_bytes: memory_bytes,
            });
        }
        let block_count = memory_bytes / BLOCK_BYTES;
        if !block_count.is_power_of_two() {
            return Err(SummaryError::InvalidBlockCount(block_count));
        }
        Ok(Self {
            block_count,
            probes,
            seed,
        })
    }

    #[inline]
    pub fn memory_bytes(&self) -> usize {
        self.block_count * BLOCK_BYTES
    }

    #[inline]
    pub fn bit_count(&self) -> usize {
        self.block_count * BLOCK_BITS
    }

    #[inline]
    pub fn block_mask(&self) -> usize {
        self.block_count - 1
    }

    fn validate(&self) -> Result<(), SummaryError> {
        if self.block_count == 0 || !self.block_count.is_power_of_two() {
            return Err(SummaryError::InvalidBlockCount(self.block_count));
        }
        if self.probes == 0 || self.probes > MAX_PROBES {
            return Err(SummaryError::InvalidProbes(self.probes));
        }
        Ok(())
    }
}

/// A fixed-memory, mergeable set-membership summary.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MergeableBloomSummary {
    config: SummaryConfig,
    blocks: Box<[CacheLineBlock]>,
    expected_items: usize,
}

impl MergeableBloomSummary {
    /// Create the default seven-probe summary sized for `expected_items`.
    pub fn with_capacity(expected_items: usize) -> Result<Self, SummaryError> {
        let config = SummaryConfig::for_capacity(expected_items, DEFAULT_PROBES, DEFAULT_SEED)?;
        Self::with_config(config, expected_items)
    }

    /// Infallible convenience constructor for the common default parameters.
    pub fn new(expected_items: usize) -> Self {
        Self::with_capacity(expected_items).expect("valid Bloom capacity")
    }

    /// Create a summary whose bitmap never exceeds `memory_limit_bytes`.
    pub fn with_memory_limit(
        expected_items: usize,
        memory_limit_bytes: usize,
    ) -> Result<Self, SummaryError> {
        let config = SummaryConfig::with_memory_limit(
            expected_items,
            memory_limit_bytes,
            DEFAULT_PROBES,
            DEFAULT_SEED,
        )?;
        Self::with_config(config, expected_items)
    }

    /// Create a summary from an explicit configuration.
    pub fn with_config(config: SummaryConfig, expected_items: usize) -> Result<Self, SummaryError> {
        config.validate()?;
        let mut blocks = Vec::with_capacity(config.block_count);
        blocks.resize(config.block_count, CacheLineBlock::default());
        Ok(Self {
            config,
            blocks: blocks.into_boxed_slice(),
            expected_items,
        })
    }

    #[inline]
    pub fn config(&self) -> &SummaryConfig {
        &self.config
    }

    #[inline]
    pub fn expected_items(&self) -> usize {
        self.expected_items
    }

    /// Exact heap bitmap size.  Insertions and merges never reallocate it.
    #[inline]
    pub fn bitmap_bytes(&self) -> usize {
        self.config.memory_bytes()
    }

    /// Bitmap plus the small owning struct; allocator overhead is platform
    /// specific and excluded.
    #[inline]
    pub fn memory_usage_bytes(&self) -> usize {
        self.bitmap_bytes() + core::mem::size_of::<Self>()
    }

    #[inline]
    pub fn blocks(&self) -> &[CacheLineBlock] {
        &self.blocks
    }

    pub fn occupied_bits(&self) -> u64 {
        self.blocks.iter().map(CacheLineBlock::count_ones).sum()
    }

    /// Conservative independent-hash FPR estimate at the configured expected
    /// load.  Observed rates should be measured with [`crate::acceptance`]
    /// or an equivalent held-out key set.
    pub fn estimated_false_positive_rate(&self) -> f64 {
        let load = self.expected_items as f64 / self.config.block_count as f64;
        let occupied_probe_probability =
            1.0 - (-(self.config.probes as f64 * load / BLOCK_BITS as f64)).exp();
        occupied_probe_probability.powi(self.config.probes as i32)
    }

    #[inline]
    fn locations(&self, fingerprint: u64) -> Locations {
        Locations::new(fingerprint, self.config.block_mask())
    }

    #[inline]
    fn set_fingerprint(&mut self, fingerprint: u64) {
        let locations = self.locations(fingerprint);
        let block = &mut self.blocks[locations.block];
        for probe in 0..self.config.probes {
            block.set_bit(locations.bit_offset(probe));
        }
    }

    #[inline]
    fn has_fingerprint(&self, fingerprint: u64) -> bool {
        let locations = self.locations(fingerprint);
        let block = &self.blocks[locations.block];
        (0..self.config.probes).all(|probe| block.has_bit(locations.bit_offset(probe)))
    }

    /// Insert a byte string or any `AsRef<[u8]>` key.
    #[inline]
    pub fn insert<K: AsRef<[u8]>>(&mut self, key: K) {
        self.insert_bytes(key.as_ref());
    }

    /// Query a byte string or any `AsRef<[u8]>` key.
    #[inline]
    pub fn contains<K: AsRef<[u8]>>(&self, key: K) -> bool {
        self.contains_bytes(key.as_ref())
    }

    #[inline]
    pub fn insert_bytes(&mut self, key: &[u8]) {
        let fingerprint = hash::hash_bytes(key, self.config.seed);
        self.set_fingerprint(fingerprint);
    }

    #[inline]
    pub fn contains_bytes(&self, key: &[u8]) -> bool {
        let fingerprint = hash::hash_bytes(key, self.config.seed);
        self.has_fingerprint(fingerprint)
    }

    #[inline]
    pub fn insert_u64(&mut self, key: u64) {
        let fingerprint = hash::hash_u64(key, self.config.seed);
        self.set_fingerprint(fingerprint);
    }

    #[inline]
    pub fn contains_u64(&self, key: u64) -> bool {
        let fingerprint = hash::hash_u64(key, self.config.seed);
        self.has_fingerprint(fingerprint)
    }

    #[inline]
    fn locations_for_u64(&self, key: u64) -> Locations {
        let fingerprint = hash::hash_u64(key, self.config.seed);
        Locations::new(fingerprint, self.config.block_mask())
    }

    #[inline]
    fn locations_hit(&self, locations: Locations) -> bool {
        let block = &self.blocks[locations.block];
        (0..self.config.probes).all(|probe| block.has_bit(locations.bit_offset(probe)))
    }

    #[inline]
    fn apply_locations(&mut self, locations: Locations) {
        let block = &mut self.blocks[locations.block];
        for probe in 0..self.config.probes {
            block.set_bit(locations.bit_offset(probe));
        }
    }

    #[inline]
    fn prefetch_block(&self, block_index: usize) {
        #[cfg(target_arch = "x86_64")]
        {
            use std::arch::x86_64::{_mm_prefetch, _MM_HINT_T0};
            let address = unsafe { self.blocks.as_ptr().add(block_index) } as *const i8;
            unsafe { _mm_prefetch(address, _MM_HINT_T0) };
        }
    }

    /// Count present keys in a batch using a fixed 64-slot prefetch pipeline.
    ///
    /// `prefetch_distance` is clamped to `1..=64`; pass `0` for scalar
    /// iteration.  The queue and all temporary state are stack/register sized,
    /// so batch processing does not grow with input length.
    pub fn count_u64_batch_prefetched(&self, keys: &[u64], prefetch_distance: usize) -> u64 {
        if keys.is_empty() {
            return 0;
        }
        if prefetch_distance == 0 {
            return keys.iter().filter(|key| self.contains_u64(**key)).count() as u64;
        }

        let distance = prefetch_distance.min(64);
        let mut queue: [Option<Locations>; 64] = [None; 64];
        let mut head = 0usize;
        let mut tail = 0usize;
        let mut queued = 0usize;
        let mut hits = 0u64;

        for key in keys {
            let locations = self.locations_for_u64(*key);
            self.prefetch_block(locations.block);

            if queued == distance {
                if let Some(old) = queue[head].take() {
                    hits += self.locations_hit(old) as u64;
                }
                head = (head + 1) % 64;
                queued -= 1;
            }

            queue[tail] = Some(locations);
            tail = (tail + 1) % 64;
            queued += 1;
        }

        while queued > 0 {
            if let Some(old) = queue[head].take() {
                hits += self.locations_hit(old) as u64;
            }
            head = (head + 1) % 64;
            queued -= 1;
        }

        hits
    }

    /// Insert a batch with the same fixed-window prefetch pipeline.
    pub fn insert_u64_batch_prefetched(&mut self, keys: &[u64], prefetch_distance: usize) {
        if keys.is_empty() {
            return;
        }
        if prefetch_distance == 0 {
            for key in keys {
                self.insert_u64(*key);
            }
            return;
        }

        let distance = prefetch_distance.min(64);
        let mut queue: [Option<Locations>; 64] = [None; 64];
        let mut head = 0usize;
        let mut tail = 0usize;
        let mut queued = 0usize;

        for key in keys {
            let locations = self.locations_for_u64(*key);
            self.prefetch_block(locations.block);

            if queued == distance {
                if let Some(old) = queue[head].take() {
                    self.apply_locations(old);
                }
                head = (head + 1) % 64;
                queued -= 1;
            }

            queue[tail] = Some(locations);
            tail = (tail + 1) % 64;
            queued += 1;
        }

        while queued > 0 {
            if let Some(old) = queue[head].take() {
                self.apply_locations(old);
            }
            head = (head + 1) % 64;
            queued -= 1;
        }
    }

    /// Merge another summary by OR-ing equal-sized blocks.
    ///
    /// Both summaries must use the same block count, probe count, and seed.
    /// The operation is commutative and associative at the bit level;
    /// merging the same summary repeatedly leaves the bitmap unchanged.
    pub fn merge(&mut self, other: &Self) -> Result<(), SummaryError> {
        if self.config != other.config {
            return Err(SummaryError::IncompatibleSummaries {
                reason: "block_count, probes, and seed must match",
            });
        }
        for (destination, source) in self.blocks.iter_mut().zip(other.blocks.iter()) {
            destination.or_assign(source);
        }
        self.expected_items = self.expected_items.max(other.expected_items);
        Ok(())
    }

    /// Merge all summaries in `summaries[0]` through `summaries[last]`.
    pub fn merge_many(summaries: &[Self]) -> Result<Self, SummaryError> {
        let first = summaries
            .first()
            .ok_or(SummaryError::EmptyMergeSet)?
            .clone();
        let mut merged = first;
        for summary in &summaries[1..] {
            merged.merge(summary)?;
        }
        Ok(merged)
    }

    /// Serialize the header and fixed-size bitmap with an FNV-1a checksum.
    pub fn encode(&self) -> Vec<u8> {
        let bitmap_len = self.config.memory_bytes();
        let mut bytes = vec![0u8; HEADER_LEN + bitmap_len];

        bytes[0..4].copy_from_slice(MAGIC);
        bytes[4] = FORMAT_VERSION;
        bytes[8..16].copy_from_slice(&(self.config.block_count as u64).to_le_bytes());
        bytes[16..20].copy_from_slice(&self.config.probes.to_le_bytes());
        bytes[24..32].copy_from_slice(&self.config.seed.to_le_bytes());
        bytes[32..40].copy_from_slice(&(self.expected_items as u64).to_le_bytes());
        bytes[40..48].copy_from_slice(&(self.blocks.len() as u64).to_le_bytes());
        bytes[48..56].copy_from_slice(&(bitmap_len as u64).to_le_bytes());

        let mut offset = HEADER_LEN;
        for block in &self.blocks {
            for word in block.words() {
                bytes[offset..offset + 8].copy_from_slice(&word.to_le_bytes());
                offset += 8;
            }
        }

        let checksum = fnv1a64_chain(&[&bytes[..56], &bytes[HEADER_LEN..]]);
        bytes[56..64].copy_from_slice(&checksum.to_le_bytes());
        bytes
    }

    /// Decode a summary produced by [`Self::encode`].
    pub fn decode(bytes: &[u8]) -> Result<Self, SummaryError> {
        if bytes.len() < HEADER_LEN {
            return Err(SummaryError::InvalidEncoding {
                reason: "shorter than header",
            });
        }
        if &bytes[0..4] != MAGIC {
            return Err(SummaryError::InvalidEncoding {
                reason: "bad magic",
            });
        }
        if bytes[4] != FORMAT_VERSION {
            return Err(SummaryError::InvalidEncoding {
                reason: "unsupported version",
            });
        }

        let stored_checksum = read_u64(bytes, 56)?;
        let actual_checksum = fnv1a64_chain(&[&bytes[..56], &bytes[HEADER_LEN..]]);
        if stored_checksum != actual_checksum {
            return Err(SummaryError::InvalidEncoding {
                reason: "checksum mismatch",
            });
        }

        let block_count = read_u64(bytes, 8)? as usize;
        let probes = read_u32(bytes, 16)?;
        let seed = read_u64(bytes, 24)?;
        let expected_items = read_u64(bytes, 32)? as usize;
        let stored_block_count = read_u64(bytes, 40)? as usize;
        let bitmap_len = read_u64(bytes, 48)? as usize;

        let config = SummaryConfig {
            block_count,
            probes,
            seed,
        };
        config.validate()?;
        if stored_block_count != block_count {
            return Err(SummaryError::InvalidEncoding {
                reason: "block count metadata mismatch",
            });
        }
        if bitmap_len != config.memory_bytes() || bytes.len() != HEADER_LEN + bitmap_len {
            return Err(SummaryError::InvalidEncoding {
                reason: "bitmap length mismatch",
            });
        }

        let mut blocks = Vec::with_capacity(block_count);
        blocks.resize(block_count, CacheLineBlock::default());
        let mut offset = HEADER_LEN;
        for block in &mut blocks {
            for word in &mut block.words {
                *word = read_u64(bytes, offset)?;
                offset += 8;
            }
        }

        Ok(Self {
            config,
            blocks: blocks.into_boxed_slice(),
            expected_items,
        })
    }
}

fn read_u32(bytes: &[u8], offset: usize) -> Result<u32, SummaryError> {
    let end = offset
        .checked_add(4)
        .filter(|end| *end <= bytes.len())
        .ok_or(SummaryError::InvalidEncoding {
            reason: "u32 field out of bounds",
        })?;
    Ok(u32::from_le_bytes(bytes[offset..end].try_into().unwrap()))
}

fn read_u64(bytes: &[u8], offset: usize) -> Result<u64, SummaryError> {
    let end = offset
        .checked_add(8)
        .filter(|end| *end <= bytes.len())
        .ok_or(SummaryError::InvalidEncoding {
            reason: "u64 field out of bounds",
        })?;
    Ok(u64::from_le_bytes(bytes[offset..end].try_into().unwrap()))
}

fn fnv1a64_chain(parts: &[&[u8]]) -> u64 {
    let mut hash = FNV_OFFSET;
    for part in parts {
        for byte in *part {
            hash ^= *byte as u64;
            hash = hash.wrapping_mul(FNV_PRIME);
        }
    }
    hash
}

/// Errors returned by configuration, merge, and decoding operations.
#[derive(Debug, PartialEq, Eq)]
pub enum SummaryError {
    InvalidProbes(u32),
    InvalidBlockCount(usize),
    BlockCountOverflow(usize),
    MemoryLimitExceeded {
        required_bytes: usize,
        limit_bytes: usize,
    },
    IncompatibleSummaries {
        reason: &'static str,
    },
    EmptyMergeSet,
    InvalidEncoding {
        reason: &'static str,
    },
}

impl fmt::Display for SummaryError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidProbes(probes) => {
                write!(f, "probe count {probes} is outside 1..={MAX_PROBES}")
            }
            Self::InvalidBlockCount(count) => {
                write!(f, "block count {count} must be a positive power of two")
            }
            Self::BlockCountOverflow(raw) => {
                write!(f, "block count for {raw} items overflows usize")
            }
            Self::MemoryLimitExceeded {
                required_bytes,
                limit_bytes,
            } => write!(
                f,
                "summary needs {required_bytes} bytes but limit is {limit_bytes}"
            ),
            Self::IncompatibleSummaries { reason } => {
                write!(f, "cannot merge incompatible summaries: {reason}")
            }
            Self::EmptyMergeSet => write!(f, "cannot merge an empty summary set"),
            Self::InvalidEncoding { reason } => write!(f, "invalid summary encoding: {reason}"),
        }
    }
}

impl std::error::Error for SummaryError {}
