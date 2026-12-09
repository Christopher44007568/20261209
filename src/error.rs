use core::fmt;

/// Stable, deterministic error type.
///
/// Every malformed-input condition maps to exactly one variant, and every
/// variant carries the absolute byte offset (from stream start) of the
/// offending byte, so error paths are reproducible across runs and chunkings.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    /// A break stop code (0xFF) appeared where no indefinite-length container
    /// is open: at the top level, inside a definite-length container, or at
    /// a map value position of an indefinite-length map.
    UnexpectedBreak { offset: u64 },
    /// The stream ended while a data item or container was still incomplete.
    Truncated { offset: u64 },
    /// Nesting exceeded the configured `max_depth`.
    DepthLimit { offset: u64 },
    /// Additional information value 28, 29, or 30 is reserved.
    InvalidAdditional { offset: u64 },
    /// A chunk of an indefinite-length byte/text string had the wrong major
    /// type, or was itself indefinite (nested indefinite strings are invalid).
    InvalidChunk { offset: u64 },
    /// A text string or text chunk was not well-formed UTF-8.
    InvalidUtf8 { offset: u64 },
    /// A length or integer argument overflowed the supported range.
    LengthOverflow { offset: u64 },
}

impl Error {
    /// Absolute byte offset of the offending byte.
    pub fn offset(&self) -> u64 {
        match *self {
            Error::UnexpectedBreak { offset }
            | Error::Truncated { offset }
            | Error::DepthLimit { offset }
            | Error::InvalidAdditional { offset }
            | Error::InvalidChunk { offset }
            | Error::InvalidUtf8 { offset }
            | Error::LengthOverflow { offset } => offset,
        }
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::UnexpectedBreak { offset } => {
                write!(f, "unexpected break stop code at offset {offset}")
            }
            Error::Truncated { offset } => {
                write!(f, "stream truncated, incomplete item at offset {offset}")
            }
            Error::DepthLimit { offset } => {
                write!(f, "nesting depth limit exceeded at offset {offset}")
            }
            Error::InvalidAdditional { offset } => {
                write!(f, "reserved additional information at offset {offset}")
            }
            Error::InvalidChunk { offset } => {
                write!(
                    f,
                    "invalid indefinite-length string chunk at offset {offset}"
                )
            }
            Error::InvalidUtf8 { offset } => {
                write!(f, "invalid UTF-8 in text string at offset {offset}")
            }
            Error::LengthOverflow { offset } => {
                write!(f, "length argument out of range at offset {offset}")
            }
        }
    }
}

impl std::error::Error for Error {}
