//! # Mergeable Bloom membership summary
//!
//! A zero-dependency Rust library for fixed-memory set membership summaries
//! with insertion, query, serialization, and order-independent merging.
//!
//! ```
//! use mergeable_bloom::MergeableBloomSummary;
//!
//! let mut local = MergeableBloomSummary::with_capacity(10_000).unwrap();
//! local.insert_u64(42);
//! local.insert(b"session-abc");
//! assert!(local.contains_u64(42));
//! assert!(local.contains(b"session-abc"));
//!
//! let mut other = MergeableBloomSummary::with_capacity(10_000).unwrap();
//! other.insert_u64(43);
//! local.merge(&other).unwrap();
//! assert!(local.contains_u64(43));
//! ```

pub mod baseline;
pub mod bloom;
pub mod hash;

pub use bloom::{
    CacheLineBlock, MergeableBloomSummary, SummaryConfig, SummaryError, BLOCK_BITS, BLOCK_BYTES,
    DEFAULT_PROBES, DEFAULT_SEED, DESIGN_ELEMENTS_PER_BLOCK, HEADER_LEN, MAX_PROBES,
    WORDS_PER_BLOCK,
};
pub use hash::Locations;
