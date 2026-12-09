//! Bounded, position-stable parsing for multi-document YAML streams.
//!
//! The core crate owns three concerns:
//! - document boundary discovery (`chunk`),
//! - bounded parallel object construction (`parse`),
//! - stable source locations and errors (`position`, `error`).
//!
//! The public object type is [`saphyr::YamlOwned`], a deterministic YAML 1.2
//! object model with insertion-ordered mappings.

mod chunk;
mod error;
mod parse;
mod position;

pub use chunk::{split_document_chunks, DocumentChunk};
pub use error::{ParseStats, StreamError};
pub use parse::{parse_str, parse_str_with_stats};
pub use position::{SourceLocation, SourceSpan};

/// Hard upper bound on simultaneously active document builders.
pub const MAX_ACTIVE_DOCUMENTS: usize = 4;

/// A YAML node. Mappings preserve source insertion order and aliases are
/// resolved, so equality is content-based.
pub type Node = saphyr::YamlOwned;

/// A parsed YAML document.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Document {
    /// Zero-based document ordinal in the stream.
    pub index: usize,
    /// Absolute source span covered by this document.
    pub span: SourceSpan,
    /// Resolved YAML content. Aliases are expanded and document-local.
    pub root: Node,
}
