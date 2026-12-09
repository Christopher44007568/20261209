//! `rust_indexio` — batched index gather/scatter with stable duplicate
//! merging, exposed to Python through a plain C ABI.
//!
//! The crate is intentionally dependency-free (std only) so it builds in
//! offline environments. The Python package in `indexio/` loads the
//! resulting cdylib via `ctypes`.

pub mod core;
pub mod error;
pub mod ffi;

pub use core::{gather, normalize_index, scatter, scratch_bytes};
pub use error::IndexError;
