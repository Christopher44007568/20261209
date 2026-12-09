//! randctl — deterministic randomness control for distributed training.
//!
//! The hard guarantee of this crate is *logical* determinism: the dropout mask
//! and augmentation plan attached to a training item depend only on
//!
//! * the run seed,
//! * the item's logical coordinates (epoch, global step, micro-batch, sample),
//! * the named stream (dropout vs. each augmentation knob).
//!
//! They never depend on the number of workers, which worker executes the item,
//! when a worker starts, or in which order items finish. Every stream is a
//! counter-based PRNG addressed by its logical key, so any worker can compute
//! any item in O(1) without touching shared mutable state.
//!
//! This repository also ships a deliberately naive baseline (one freshly
//! seeded PRNG per item) and a benchmark showing the cached implementation
//! clears the required 1.5x throughput bar.

#![forbid(unsafe_code)]

pub mod augment;
pub mod baseline;
pub mod cache;
pub mod dropout;
pub mod key;
pub mod schedule;
pub mod splitmix;

pub use augment::{AugmentPlan, AugmentSpec};
pub use cache::PlanCache;
pub use dropout::{dropout_mask, DropoutSpec};
pub use key::{StreamKey, TaskId};
pub use schedule::{Plan, WorkItem};
pub use splitmix::{mix64, SplitMix64};
