use core::fmt;

/// Stable category for a malformed RESP3 frame.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ErrorKind {
    /// The first byte of a frame is not a supported RESP type marker.
    InvalidMarker { byte: u8 },
    /// A decimal length or integer header is missing digits, overflows, or
    /// uses an invalid sign/leading-zero form.
    InvalidNumber { reason: &'static str },
    /// A line-oriented frame did not end with CRLF at the expected position.
    InvalidLineEnding,
    /// A bulk/verbatim payload was not followed by CRLF.
    InvalidBulkEnding,
    /// A verbatim string payload did not contain `encoding:data`.
    InvalidVerbatimPrefix,
    /// Nesting exceeded [`crate::Options::max_depth`].
    DepthLimit { depth: usize },
    /// A header line exceeded the configured bounded header buffer.
    HeaderTooLong { limit: usize },
    /// The stream ended before the current frame was complete.
    Truncated { expected: &'static str },
    /// A container or attribute header declared too many child values.
    CountOverflow,
}

/// A parse diagnostic with absolute positions in the input byte stream.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParseError {
    pub kind: ErrorKind,
    /// Absolute offset of the byte that caused the diagnostic.
    pub offset: u64,
    /// Absolute start of the top-level frame containing the error.
    pub frame_start: u64,
    /// Known deterministic resynchronization point, when the frame boundary
    /// can be computed without scanning.
    pub resume_offset: Option<u64>,
}

impl ParseError {
    pub(crate) fn new(
        kind: ErrorKind,
        offset: u64,
        frame_start: u64,
        resume_offset: Option<u64>,
    ) -> Self {
        Self {
            kind,
            offset,
            frame_start,
            resume_offset,
        }
    }

    pub fn offset(&self) -> u64 {
        self.offset
    }

    pub fn frame_start(&self) -> u64 {
        self.frame_start
    }
}

impl fmt::Display for ParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "RESP3 parse error at byte {} (frame starts at {}): {}",
            self.offset, self.frame_start, self.kind
        )?;
        if let Some(resume) = self.resume_offset {
            write!(f, "; resuming at byte {resume}")?;
        }
        Ok(())
    }
}

impl fmt::Display for ErrorKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ErrorKind::InvalidMarker { byte } => {
                write!(f, "invalid RESP marker 0x{byte:02x}")
            }
            ErrorKind::InvalidNumber { reason } => write!(f, "invalid number: {reason}"),
            ErrorKind::InvalidLineEnding => write!(f, "expected CRLF line ending"),
            ErrorKind::InvalidBulkEnding => write!(f, "bulk payload is not followed by CRLF"),
            ErrorKind::InvalidVerbatimPrefix => {
                write!(f, "verbatim string must start with encoding:")
            }
            ErrorKind::DepthLimit { depth } => {
                write!(f, "nesting depth {depth} exceeds configured limit")
            }
            ErrorKind::HeaderTooLong { limit } => {
                write!(f, "header line exceeds {limit} bytes")
            }
            ErrorKind::Truncated { expected } => {
                write!(f, "unexpected end of input while expecting {expected}")
            }
            ErrorKind::CountOverflow => write!(f, "declared count does not fit platform"),
        }
    }
}

impl std::error::Error for ParseError {}
