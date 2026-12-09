//! Zero-copy, incremental CBOR (RFC 8949) streaming decoder.
//!
//! Design goals:
//! - Handles indefinite-length arrays, maps, and byte/text strings.
//! - Iterative state machine (no recursion): recursive containers cannot
//!   overflow the call stack; nesting is bounded by a configurable depth limit.
//! - Deterministic value and error paths: every malformed input maps to one
//!   stable [`Error`] variant carrying the absolute byte offset.
//! - Constant memory: completed objects are never retained; events borrow
//!   directly from the caller-supplied input buffer.

mod decoder;
mod error;
mod event;

pub mod baseline;
pub mod value;

pub use decoder::{Decoder, Options};
pub use error::Error;
pub use event::Event;
