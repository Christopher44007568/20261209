use crate::error::Error;
use crate::event::Event;

/// Decoder configuration.
#[derive(Debug, Clone, Copy)]
pub struct Options {
    /// Maximum open-container nesting depth. Default: 128.
    pub max_depth: usize,
}

impl Default for Options {
    fn default() -> Self {
        Options { max_depth: 128 }
    }
}

/// One open container on the explicit stack (no recursion).
#[derive(Debug, Clone, Copy)]
enum Frame {
    /// Definite-length array: remaining item count.
    Array {
        remaining: u64,
    },
    /// Definite-length map: remaining item count (2 per pair).
    Map {
        remaining: u64,
    },
    IndefArray,
    /// Indefinite-length map; a break is only legal at a key position.
    IndefMap {
        expecting_key: bool,
    },
    /// Inside an indefinite-length byte string, expecting a chunk or break.
    IndefBytes,
    /// Inside an indefinite-length text string, expecting a chunk or break.
    IndefText,
}

/// Incremental, zero-copy CBOR decoder.
///
/// Feed input with [`Decoder::next`], which borrows from the caller's buffer
/// and advances it past the consumed bytes. The only retained state is the
/// container stack, bounded by `max_depth`; peak memory never grows with the
/// number of completed objects.
pub struct Decoder {
    stack: Vec<Frame>,
    max_depth: usize,
    /// Absolute offset of the start of the current input slice.
    offset: u64,
    /// True when the last non-empty input ended mid-item.
    pending: bool,
}

impl Default for Decoder {
    fn default() -> Self {
        Self::new()
    }
}

impl Decoder {
    pub fn new() -> Self {
        Self::with_options(Options::default())
    }

    pub fn with_options(opts: Options) -> Self {
        Decoder {
            stack: Vec::new(),
            max_depth: opts.max_depth,
            offset: 0,
            pending: false,
        }
    }

    /// Absolute stream offset of the next unconsumed byte.
    pub fn offset(&self) -> u64 {
        self.offset
    }

    /// Number of currently open containers (bounded by `max_depth`).
    pub fn depth(&self) -> usize {
        self.stack.len()
    }

    /// Signal end of input. Returns `Err(Truncated)` if any item or
    /// container is still incomplete; the offset is where decoding stalled.
    pub fn finish(&self) -> Result<(), Error> {
        if self.stack.is_empty() && !self.pending {
            Ok(())
        } else {
            Err(Error::Truncated {
                offset: self.offset,
            })
        }
    }

    /// Attempt to decode the next event from `input`, advancing the slice
    /// past consumed bytes. Returns `Ok(None)` when more bytes are needed;
    /// in that case `input` is left unchanged.
    pub fn next<'a>(&mut self, input: &mut &'a [u8]) -> Result<Option<Event<'a>>, Error> {
        // Cascading close: a definite container whose last child has completed
        // closes without consuming further input.
        if let Some(frame) = self.stack.last() {
            let done = match frame {
                Frame::Array { remaining } | Frame::Map { remaining } => *remaining == 0,
                _ => false,
            };
            if done {
                self.stack.pop();
                return Ok(Some(Event::ContainerEnd));
            }
        }
        if input.is_empty() {
            return Ok(None);
        }
        match self.step(input)? {
            Some((event, consumed)) => {
                self.offset += consumed as u64;
                *input = &input[consumed..];
                self.pending = false;
                Ok(Some(event))
            }
            None => {
                self.pending = true;
                Ok(None)
            }
        }
    }
}

impl Decoder {
    /// Decode exactly one event from the front of `buf` (non-empty).
    /// Returns `Ok(None)` when the buffer does not yet hold a complete item;
    /// nothing is consumed in that case.
    fn step<'a>(&mut self, buf: &'a [u8]) -> Result<Option<(Event<'a>, usize)>, Error> {
        // Inside an indefinite-length string only chunks or a break may follow.
        match self.stack.last() {
            Some(Frame::IndefBytes) => return self.string_chunk(buf, 2),
            Some(Frame::IndefText) => return self.string_chunk(buf, 3),
            _ => {}
        }
        if buf[0] == BREAK {
            return self.handle_break().map(Some);
        }
        let header = match parse_header(buf, self.offset)? {
            Some(h) => h,
            None => return Ok(None),
        };
        self.dispatch(header, buf)
    }

    /// A break stop code was seen. It is only legal as the terminator of the
    /// innermost indefinite-length container (and, for maps, only at a key
    /// position); every other placement is a stable `UnexpectedBreak` error.
    fn handle_break(&mut self) -> Result<(Event<'static>, usize), Error> {
        let legal = match self.stack.last() {
            Some(Frame::IndefArray) => true,
            Some(Frame::IndefMap { expecting_key }) => *expecting_key,
            _ => false,
        };
        if !legal {
            return Err(Error::UnexpectedBreak {
                offset: self.offset,
            });
        }
        self.stack.pop();
        Ok((Event::ContainerEnd, 1))
    }

    /// Parse one chunk of an indefinite-length byte/text string.
    /// `want_major` is 2 for bytes, 3 for text.
    fn string_chunk<'a>(
        &mut self,
        buf: &'a [u8],
        want_major: u8,
    ) -> Result<Option<(Event<'a>, usize)>, Error> {
        if buf[0] == BREAK {
            self.stack.pop();
            return Ok(Some((Event::ContainerEnd, 1)));
        }
        let header = match parse_header(buf, self.offset)? {
            Some(h) => h,
            None => return Ok(None),
        };
        let len = match (&header.arg, header.major == want_major) {
            (Arg::Value(n), true) => *n,
            // Wrong major type, or a nested indefinite-length string.
            _ => {
                return Err(Error::InvalidChunk {
                    offset: self.offset,
                })
            }
        };
        let len = usize::try_from(len).map_err(|_| Error::LengthOverflow {
            offset: self.offset,
        })?;
        let total = header.len + len;
        if buf.len() < total {
            return Ok(None);
        }
        let data = &buf[header.len..total];
        let event = if want_major == 2 {
            Event::BytesChunk(data)
        } else {
            let text = std::str::from_utf8(data).map_err(|_| Error::InvalidUtf8 {
                offset: self.offset + header.len as u64,
            })?;
            Event::TextChunk(text)
        };
        Ok(Some((event, total)))
    }

    /// Dispatch on a parsed header for a regular (non-chunk) position.
    fn dispatch<'a>(
        &mut self,
        header: Header,
        buf: &'a [u8],
    ) -> Result<Option<(Event<'a>, usize)>, Error> {
        let offset = self.offset;
        match header.major {
            0 => {
                let n = header.value(offset)?;
                self.item_started();
                Ok(Some((Event::Uint(n), header.len)))
            }
            1 => {
                let n = header.value(offset)?;
                self.item_started();
                Ok(Some((Event::Nint(n), header.len)))
            }
            2 => self.definite_data(header, buf, false),
            3 => self.definite_data(header, buf, true),
            4 => match header.arg {
                Arg::Value(n) => {
                    self.push(Frame::Array { remaining: n }, offset)?;
                    Ok(Some((Event::ArrayStart(n), header.len)))
                }
                Arg::Indefinite => {
                    self.push(Frame::IndefArray, offset)?;
                    Ok(Some((Event::ArrayStartIndef, header.len)))
                }
            },
            5 => match header.arg {
                Arg::Value(n) => {
                    let items = n.checked_mul(2).ok_or(Error::LengthOverflow { offset })?;
                    self.push(Frame::Map { remaining: items }, offset)?;
                    Ok(Some((Event::MapStart(n), header.len)))
                }
                Arg::Indefinite => {
                    self.push(
                        Frame::IndefMap {
                            expecting_key: true,
                        },
                        offset,
                    )?;
                    Ok(Some((Event::MapStartIndef, header.len)))
                }
            },
            6 => {
                let n = header.value(offset)?;
                // A tag decorates the following item; the pair counts as one
                // item in the parent, so do not call item_started here.
                Ok(Some((Event::Tag(n), header.len)))
            }
            7 => {
                let event = self.simple_or_float(&header)?;
                self.item_started();
                Ok(Some((event, header.len)))
            }
            _ => unreachable!(),
        }
    }

    /// Definite- or indefinite-length byte/text string (major 2/3).
    fn definite_data<'a>(
        &mut self,
        header: Header,
        buf: &'a [u8],
        is_text: bool,
    ) -> Result<Option<(Event<'a>, usize)>, Error> {
        let offset = self.offset;
        match header.arg {
            Arg::Indefinite => {
                let frame = if is_text {
                    Frame::IndefText
                } else {
                    Frame::IndefBytes
                };
                self.push(frame, offset)?;
                let event = if is_text {
                    Event::TextStartIndef
                } else {
                    Event::BytesStartIndef
                };
                Ok(Some((event, header.len)))
            }
            Arg::Value(n) => {
                let len = usize::try_from(n).map_err(|_| Error::LengthOverflow { offset })?;
                let total = header.len + len;
                if buf.len() < total {
                    return Ok(None);
                }
                let data = &buf[header.len..total];
                let event = if is_text {
                    let text = std::str::from_utf8(data).map_err(|_| Error::InvalidUtf8 {
                        offset: offset + header.len as u64,
                    })?;
                    Event::Text(text)
                } else {
                    Event::Bytes(data)
                };
                self.item_started();
                Ok(Some((event, total)))
            }
        }
    }

    /// Major type 7: simple values and floats.
    fn simple_or_float(&self, header: &Header) -> Result<Event<'static>, Error> {
        let offset = self.offset;
        let event = match header.arg {
            Arg::Indefinite => {
                // 0xFF is handled before dispatch; anything else is reserved.
                return Err(Error::InvalidAdditional { offset });
            }
            Arg::Value(n) => match header.len {
                1 | 2 => match n {
                    20 => Event::Bool(false),
                    21 => Event::Bool(true),
                    22 => Event::Null,
                    23 => Event::Undefined,
                    24..=31 => return Err(Error::InvalidAdditional { offset }),
                    v => Event::Simple(v as u8),
                },
                3 => Event::Float16(half_to_f32(n as u16)),
                5 => Event::Float32(f32::from_bits(n as u32)),
                9 => Event::Float64(f64::from_bits(n)),
                _ => unreachable!(),
            },
        };
        Ok(event)
    }

    /// Record that one item began inside the innermost container.
    fn item_started(&mut self) {
        if let Some(frame) = self.stack.last_mut() {
            match frame {
                Frame::Array { remaining } | Frame::Map { remaining } => {
                    *remaining = remaining.saturating_sub(1);
                }
                Frame::IndefMap { expecting_key } => {
                    *expecting_key = !*expecting_key;
                }
                _ => {}
            }
        }
    }

    /// Push a container frame, enforcing the depth limit, and count the new
    /// container as one item of its parent.
    fn push(&mut self, frame: Frame, offset: u64) -> Result<(), Error> {
        if self.stack.len() >= self.max_depth {
            return Err(Error::DepthLimit { offset });
        }
        self.item_started();
        self.stack.push(frame);
        Ok(())
    }
}

/// Parsed item header: major type (0..=7) and argument.
struct Header {
    major: u8,
    arg: Arg,
    len: usize,
}

impl Header {
    fn value(&self, offset: u64) -> Result<u64, Error> {
        match self.arg {
            Arg::Value(n) => Ok(n),
            // Indefinite-length is only meaningful for major types 2..=5.
            Arg::Indefinite => Err(Error::InvalidAdditional { offset }),
        }
    }
}

enum Arg {
    Value(u64),
    Indefinite,
}

const BREAK: u8 = 0xff;

fn parse_header(buf: &[u8], offset: u64) -> Result<Option<Header>, Error> {
    let initial = buf[0];
    let major = initial >> 5;
    let ai = initial & 0x1f;
    let (arg, len) = match ai {
        0..=23 => (Arg::Value(ai as u64), 1),
        24 => {
            if buf.len() < 2 {
                return Ok(None);
            }
            (Arg::Value(buf[1] as u64), 2)
        }
        25 => {
            if buf.len() < 3 {
                return Ok(None);
            }
            (Arg::Value(u16::from_be_bytes([buf[1], buf[2]]) as u64), 3)
        }
        26 => {
            if buf.len() < 5 {
                return Ok(None);
            }
            (
                Arg::Value(u32::from_be_bytes([buf[1], buf[2], buf[3], buf[4]]) as u64),
                5,
            )
        }
        27 => {
            if buf.len() < 9 {
                return Ok(None);
            }
            let mut b = [0u8; 8];
            b.copy_from_slice(&buf[1..9]);
            (Arg::Value(u64::from_be_bytes(b)), 9)
        }
        28..=30 => return Err(Error::InvalidAdditional { offset }),
        31 => (Arg::Indefinite, 1),
        _ => unreachable!(),
    };
    Ok(Some(Header { major, arg, len }))
}

/// Convert a half-precision float bit pattern to `f32`.
fn half_to_f32(h: u16) -> f32 {
    let sign = (h >> 15) & 1;
    let exp = (h >> 10) & 0x1f;
    let mant = (h & 0x03ff) as f32;
    let v = match exp {
        0 => mant * f32::powi(2.0, -24),
        31 => {
            if mant == 0.0 {
                f32::INFINITY
            } else {
                f32::NAN
            }
        }
        _ => (1024.0 + mant) * f32::powi(2.0, exp as i32 - 25),
    };
    if sign == 1 {
        -v
    } else {
        v
    }
}
