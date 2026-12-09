//! Streaming parser for length-prefixed messages.
//!
//! Wire format: `varint(payload_len) || payload`, messages concatenated.
//! The varint is unsigned LEB128, at most 10 bytes (u64).
//!
//! Guarantees:
//! - Handles a varint split across any number of `feed` calls.
//! - Handles payloads fragmented across arbitrary chunk boundaries.
//! - Handles any number of consecutive messages in one chunk.
//! - Every message is committed to the sink exactly once.
//! - Error offsets are absolute stream positions and are identical
//!   regardless of how the input is fragmented.
//! - Parser state memory never exceeds `limit + MAX_VARINT_LEN` bytes.

mod varint;

pub use varint::MAX_VARINT_LEN;

/// Category of parse failure.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ErrorKind {
    /// More than 10 varint bytes, or the 10th byte would overflow a u64.
    VarintOverflow,
    /// Declared payload length exceeds the configured per-message limit.
    LengthTooLarge,
    /// `finish` was called with a partial message still buffered.
    UnexpectedEof,
}

/// A parse failure. `offset` is the absolute stream position:
/// - `VarintOverflow`: position of the offending varint byte.
/// - `LengthTooLarge`: position of the first payload byte (end of header).
/// - `UnexpectedEof`: position one past the last byte consumed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ParseError {
    pub kind: ErrorKind,
    pub offset: u64,
    /// Declared length, for `LengthTooLarge`; otherwise 0.
    pub length: u64,
}

impl std::fmt::Display for ParseError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.kind {
            ErrorKind::VarintOverflow => {
                write!(f, "varint overflow at stream offset {}", self.offset)
            }
            ErrorKind::LengthTooLarge => write!(
                f,
                "declared length {} exceeds limit at stream offset {}",
                self.length, self.offset
            ),
            ErrorKind::UnexpectedEof => {
                write!(f, "truncated message at stream offset {}", self.offset)
            }
        }
    }
}

impl std::error::Error for ParseError {}

/// Streaming length-prefixed message parser.
///
/// Feed arbitrary byte chunks; complete messages are delivered to a sink
/// closure exactly once. Message slices borrow from either the input chunk
/// or the internal reassembly buffer and are valid for the duration of the
/// sink call.
pub struct Parser {
    /// Maximum payload length in bytes.
    limit: u64,
    /// Reassembly buffer for a message spanning chunk boundaries.
    /// Capacity is bounded by `limit + MAX_VARINT_LEN`.
    buf: Vec<u8>,
    /// Absolute stream offset of `buf[0]` (and of the next byte when `buf`
    /// is empty).
    offset: u64,
    /// Latched failure: once set, every subsequent call returns it.
    failed: Option<ParseError>,
}

impl Parser {
    /// Create a parser accepting payloads of at most `limit` bytes.
    pub fn new(limit: u64) -> Self {
        Parser {
            limit,
            buf: Vec::new(),
            offset: 0,
            failed: None,
        }
    }

    /// Heap bytes currently held by the parser state. Never exceeds
    /// `limit + MAX_VARINT_LEN`.
    pub fn state_capacity(&self) -> usize {
        self.buf.capacity()
    }

    /// Absolute offset of the next unconsumed stream byte.
    pub fn stream_offset(&self) -> u64 {
        self.offset + self.buf.len() as u64
    }

    /// Feed one chunk. `sink` is invoked exactly once per complete message.
    ///
    /// On error the parser is poisoned: messages already committed stay
    /// committed, and every later call returns the same error.
    pub fn feed(
        &mut self,
        mut input: &[u8],
        sink: &mut dyn FnMut(&[u8]),
    ) -> Result<(), ParseError> {
        if let Some(err) = self.failed {
            return Err(err);
        }
        match self.run(&mut input, sink) {
            Ok(()) => Ok(()),
            Err(err) => {
                self.failed = Some(err);
                Err(err)
            }
        }
    }

    /// Signal end of stream. Fails if a partial message is still buffered.
    pub fn finish(&mut self) -> Result<(), ParseError> {
        if let Some(err) = self.failed {
            return Err(err);
        }
        if self.buf.is_empty() {
            Ok(())
        } else {
            let err = ParseError {
                kind: ErrorKind::UnexpectedEof,
                offset: self.stream_offset(),
                length: 0,
            };
            self.failed = Some(err);
            Err(err)
        }
    }

    fn run(&mut self, input: &mut &[u8], sink: &mut dyn FnMut(&[u8])) -> Result<(), ParseError> {
        if !self.buf.is_empty() {
            self.complete_pending(input, sink)?;
        }
        // Fast path: parse straight out of the input chunk, zero copies.
        let mut cur: &[u8] = input;
        loop {
            match varint::decode(cur) {
                varint::Decode::Incomplete => {
                    self.stash(cur);
                    *input = &cur[cur.len()..];
                    return Ok(());
                }
                varint::Decode::Overflow { consumed } => {
                    return Err(ParseError {
                        kind: ErrorKind::VarintOverflow,
                        offset: self.stream_offset() + consumed as u64 - 1,
                        length: 0,
                    });
                }
                varint::Decode::Value { value, len } => {
                    if value > self.limit {
                        return Err(ParseError {
                            kind: ErrorKind::LengthTooLarge,
                            offset: self.stream_offset() + len as u64,
                            length: value,
                        });
                    }
                    let payload_len = value as usize;
                    let rest = &cur[len..];
                    if rest.len() < payload_len {
                        self.stash(cur);
                        *input = &cur[cur.len()..];
                        return Ok(());
                    }
                    sink(&rest[..payload_len]);
                    self.advance(len + payload_len);
                    cur = &rest[payload_len..];
                }
            }
        }
    }

    /// Complete a pending message that straddles a chunk boundary.
    fn complete_pending(
        &mut self,
        input: &mut &[u8],
        sink: &mut dyn FnMut(&[u8]),
    ) -> Result<(), ParseError> {
        // Finish the header first; a split varint needs at most a few bytes.
        let header = match varint::decode(&self.buf) {
            varint::Decode::Value { value, len } => Some((value, len)),
            varint::Decode::Overflow { consumed } => {
                return Err(ParseError {
                    kind: ErrorKind::VarintOverflow,
                    offset: self.offset + consumed as u64 - 1,
                    length: 0,
                });
            }
            varint::Decode::Incomplete => {
                let cur: &[u8] = input;
                let need = (MAX_VARINT_LEN - self.buf.len()).min(cur.len());
                self.buf.extend_from_slice(&cur[..need]);
                *input = &cur[need..];
                match varint::decode(&self.buf) {
                    varint::Decode::Incomplete => return Ok(()), // still short
                    varint::Decode::Overflow { consumed } => {
                        return Err(ParseError {
                            kind: ErrorKind::VarintOverflow,
                            offset: self.offset + consumed as u64 - 1,
                            length: 0,
                        });
                    }
                    varint::Decode::Value { value, len } => Some((value, len)),
                }
            }
        };
        let (value, header_len) = header.unwrap();
        if value > self.limit {
            return Err(ParseError {
                kind: ErrorKind::LengthTooLarge,
                offset: self.offset + header_len as u64,
                length: value,
            });
        }
        let total = header_len + value as usize;
        let need = total - self.buf.len();
        let cur: &[u8] = input;
        let take = need.min(cur.len());
        self.buf.reserve_exact(need);
        self.buf.extend_from_slice(&cur[..take]);
        *input = &cur[take..];
        if self.buf.len() < total {
            return Ok(()); // payload still fragmented
        }
        sink(&self.buf[header_len..total]);
        self.buf.clear();
        self.offset += total as u64;
        Ok(())
    }

    /// Buffer the unparseable tail of a chunk. The tail is always strictly
    /// inside one message, so capacity stays below `limit + MAX_VARINT_LEN`.
    fn stash(&mut self, tail: &[u8]) {
        self.buf.reserve_exact(tail.len());
        self.buf.extend_from_slice(tail);
    }

    /// Record `n` bytes committed directly from the input chunk.
    fn advance(&mut self, n: usize) {
        self.offset += n as u64;
    }
}
