//! jsonstream — incremental (streaming) JSON parser producing SAX-style events.
//!
//! Feed arbitrary byte chunks with [`Parser::feed`]; events are produced as
//! soon as the underlying tokens complete, before the input ends. The event
//! stream is identical regardless of how the input is chunked (byte-by-byte,
//! random splits, or large bursts): every input byte is consumed exactly once
//! by a resumable state machine, and only an incomplete trailing token is
//! buffered between feeds.
//!
//! The parser accepts a stream of top-level JSON values (concatenated JSON /
//! JSON Lines) unless [`Options::allow_multiple_top_level`] is disabled.

use std::fmt;

/// A single SAX-style parse event.
#[derive(Debug, Clone, PartialEq)]
pub enum Event {
    StartObject,
    EndObject,
    StartArray,
    EndArray,
    /// Object key (decoded).
    Key(String),
    /// String value (decoded).
    Str(String),
    /// Raw JSON number text, exactly as it appeared in the input.
    Number(String),
    Bool(bool),
    Null,
}

/// Classification of parse errors.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ErrorKind {
    /// A byte that cannot start/continue the expected grammar production.
    UnexpectedChar,
    /// Input ended in the middle of a value or container.
    UnexpectedEof,
    /// Malformed number literal.
    InvalidNumber,
    /// Unknown `\x` escape sequence.
    InvalidEscape,
    /// Non-hex digit inside a `\uXXXX` escape.
    InvalidUnicodeEscape,
    /// Unpaired UTF-16 surrogate in a `\uXXXX` escape.
    LoneSurrogate,
    /// Bytes that are not valid UTF-8 (inside or outside strings).
    InvalidUtf8,
    /// Unescaped control character (< 0x20) inside a string.
    ControlCharInString,
    /// Non-whitespace data after a completed single top-level document.
    TrailingData,
    /// Nesting deeper than [`Options::max_depth`].
    DepthLimit,
    /// A single string/number token larger than [`Options::max_token`].
    TokenLimit,
}

/// A parse error with the absolute byte offset in the stream.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Error {
    pub kind: ErrorKind,
    /// Absolute byte offset (across all feeds) at which the error was detected.
    pub offset: u64,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:?} at byte offset {}", self.kind, self.offset)
    }
}

impl std::error::Error for Error {}

/// Tunable resource limits. Defaults keep memory bounded for hostile input.
#[derive(Debug, Clone, Copy)]
pub struct Options {
    /// Maximum container nesting depth. Default: 512.
    pub max_depth: usize,
    /// Maximum size in bytes of one string/number token. Default: 64 MiB.
    pub max_token: usize,
    /// Accept a stream of top-level values (default). If false, trailing
    /// non-whitespace after the first complete document is an error.
    pub allow_multiple_top_level: bool,
}

impl Default for Options {
    fn default() -> Self {
        Options {
            max_depth: 512,
            max_token: 64 * 1024 * 1024,
            allow_multiple_top_level: true,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Frame {
    Obj,
    Arr,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum State {
    /// Expecting a value.
    Value,
    /// In object, expecting first key or `}`.
    KeyOrEnd,
    /// In object after `,`, expecting a key.
    Key,
    /// After a key, expecting `:`.
    Colon,
    /// In object after a value, expecting `,` or `}`.
    ObjAfterValue,
    /// In array, expecting first value or `]`.
    ArrValueOrEnd,
    /// In array after a value, expecting `,` or `]`.
    ArrAfterValue,
    /// Between top-level values.
    Top,
    /// Inside a `"..."` string; decoded bytes accumulate in `token`.
    InString,
    /// Just consumed `\` inside a string.
    Escape,
    /// High surrogate seen; expecting `\`.
    EscapePairSlash,
    /// High surrogate seen; expecting `u` after `\`.
    EscapePairU,
    /// Collecting 4 hex digits of a `\uXXXX` escape.
    Unicode,
    /// Inside a number literal; raw bytes accumulate in `token`.
    Number,
    /// Inside a `true`/`false`/`null` literal.
    Keyword,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Kw {
    True,
    False,
    Null,
}

impl Kw {
    fn literal(self) -> &'static [u8] {
        match self {
            Kw::True => b"true",
            Kw::False => b"false",
            Kw::Null => b"null",
        }
    }
}

/// Number-literal DFA states (JSON grammar).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Num {
    Start,
    Minus,
    IntZero,
    Int,
    Frac,
    FracDigits,
    ExpSign,
    Exp,
    ExpDigits,
}

impl Num {
    fn is_final(self) -> bool {
        matches!(
            self,
            Num::IntZero | Num::Int | Num::FracDigits | Num::ExpDigits
        )
    }
}

enum NumStep {
    Next(Num),
    End,
    Invalid,
}

fn is_num_char(b: u8) -> bool {
    b.is_ascii_digit() || matches!(b, b'-' | b'+' | b'.' | b'e' | b'E')
}

fn num_step(st: Num, b: u8) -> NumStep {
    use Num::*;
    use NumStep::*;
    let next = match (st, b) {
        (Start, b'-') => Minus,
        (Start | Minus, b'0') => IntZero,
        (Start | Minus, b'1'..=b'9') => Int,
        (Int, b'0'..=b'9') => Int,
        (IntZero | Int, b'.') => Frac,
        (Frac, b'0'..=b'9') => FracDigits,
        (FracDigits, b'0'..=b'9') => FracDigits,
        (IntZero | Int | FracDigits, b'e' | b'E') => ExpSign,
        (ExpSign, b'+' | b'-') => Exp,
        (ExpSign | Exp, b'0'..=b'9') => ExpDigits,
        (ExpDigits, b'0'..=b'9') => ExpDigits,
        _ => {
            return if st.is_final() && !is_num_char(b) {
                End
            } else {
                Invalid
            };
        }
    };
    Next(next)
}

/// Result of probing a UTF-8 sequence at the start of a slice.
enum Utf8 {
    /// Complete valid sequence of this many bytes.
    Valid(usize),
    /// Valid prefix of a sequence; more bytes needed.
    Incomplete,
    /// Invalid byte or continuation.
    Invalid,
}

fn utf8_check(s: &[u8]) -> Utf8 {
    let (len, lo, hi) = match s[0] {
        0xC2..=0xDF => (2usize, 0x80u8, 0xBFu8),
        0xE0 => (3, 0xA0, 0xBF),
        0xE1..=0xEC => (3, 0x80, 0xBF),
        0xED => (3, 0x80, 0x9F),
        0xEE..=0xEF => (3, 0x80, 0xBF),
        0xF0 => (4, 0x90, 0xBF),
        0xF1..=0xF3 => (4, 0x80, 0xBF),
        0xF4 => (4, 0x80, 0x8F),
        _ => return Utf8::Invalid,
    };
    if s.len() < 2 {
        return Utf8::Incomplete;
    }
    if s[1] < lo || s[1] > hi {
        return Utf8::Invalid;
    }
    for k in 2..len {
        if s.len() <= k {
            return Utf8::Incomplete;
        }
        if !(0x80..=0xBF).contains(&s[k]) {
            return Utf8::Invalid;
        }
    }
    Utf8::Valid(len)
}

fn hex_val(b: u8) -> Option<u32> {
    match b {
        b'0'..=b'9' => Some((b - b'0') as u32),
        b'a'..=b'f' => Some((b - b'a' + 10) as u32),
        b'A'..=b'F' => Some((b - b'A' + 10) as u32),
        _ => None,
    }
}

fn push_char(token: &mut Vec<u8>, c: u32) {
    // `c` is guaranteed to be a valid scalar value by the caller.
    let ch = char::from_u32(c).expect("valid scalar value");
    let mut tmp = [0u8; 4];
    token.extend_from_slice(ch.encode_utf8(&mut tmp).as_bytes());
}

/// Incremental JSON parser. Reusable via [`Parser::reset`].
///
/// After any `Err` return the parser state is undefined; call [`Parser::reset`]
/// before reusing it.
pub struct Parser {
    opt: Options,
    /// Bytes fed but not yet consumed (at most one partial token).
    buf: Vec<u8>,
    /// Consume cursor within `buf`.
    pos: usize,
    /// Absolute stream offset of `buf[0]`.
    base: u64,
    stack: Vec<Frame>,
    state: State,
    /// Decoded string bytes / raw number bytes for the current token.
    token: Vec<u8>,
    str_is_key: bool,
    kw: Kw,
    kw_pos: usize,
    num: Num,
    uni_val: u32,
    uni_left: u8,
    uni_high: Option<u32>,
    seen_top: bool,
}

impl Default for Parser {
    fn default() -> Self {
        Self::new()
    }
}

impl Parser {
    pub fn new() -> Self {
        Self::with_options(Options::default())
    }

    pub fn with_options(opt: Options) -> Self {
        Parser {
            opt,
            buf: Vec::new(),
            pos: 0,
            base: 0,
            stack: Vec::new(),
            state: State::Value,
            token: Vec::new(),
            str_is_key: false,
            kw: Kw::Null,
            kw_pos: 0,
            num: Num::Start,
            uni_val: 0,
            uni_left: 0,
            uni_high: None,
            seen_top: false,
        }
    }

    /// Restore the parser to its initial state, keeping allocations.
    pub fn reset(&mut self) {
        self.buf.clear();
        self.pos = 0;
        self.base = 0;
        self.stack.clear();
        self.state = State::Value;
        self.token.clear();
        self.str_is_key = false;
        self.kw = Kw::Null;
        self.kw_pos = 0;
        self.num = Num::Start;
        self.uni_val = 0;
        self.uni_left = 0;
        self.uni_high = None;
        self.seen_top = false;
    }

    /// Feed one chunk of input; returns the events completed by it.
    pub fn feed(&mut self, data: &[u8]) -> Result<Vec<Event>, Error> {
        let mut events = Vec::new();
        self.feed_into(data, &mut events)?;
        Ok(events)
    }

    /// Like [`Parser::feed`], but appends into a caller-provided buffer so
    /// allocations can be reused across feeds.
    pub fn feed_into(&mut self, data: &[u8], events: &mut Vec<Event>) -> Result<(), Error> {
        self.buf.extend_from_slice(data);
        self.run(events)?;
        if self.pos > 0 {
            self.buf.drain(..self.pos);
            self.base += self.pos as u64;
            self.pos = 0;
        }
        Ok(())
    }

    /// Signal end of input. Flushes a trailing number token and verifies the
    /// stream ended at a value boundary; returns any final events.
    pub fn finish(&mut self) -> Result<Vec<Event>, Error> {
        let mut events = Vec::new();
        self.finish_into(&mut events)?;
        Ok(events)
    }

    /// Flush end-of-input state into a caller-owned event buffer.
    ///
    /// If a complete trailing number is present, its [`Event::Number`] is
    /// appended before EOF validation. When the stream is truncated inside
    /// an object/array/string or after an incomplete token, this returns the
    /// corresponding [`Error`] while preserving all events already appended to
    /// `events`.
    pub fn finish_into(&mut self, events: &mut Vec<Event>) -> Result<(), Error> {
        if self.state == State::Number {
            if self.num.is_final() {
                self.finish_number(events);
            } else {
                return Err(self.err(ErrorKind::InvalidNumber));
            }
        }
        match self.state {
            State::Top => Ok(()),
            // Empty stream (no value ever started) is acceptable.
            State::Value if self.stack.is_empty() => Ok(()),
            _ => Err(self.err(ErrorKind::UnexpectedEof)),
        }
    }

    fn err(&self, kind: ErrorKind) -> Error {
        Error {
            kind,
            offset: self.base + self.pos as u64,
        }
    }

    fn err_at(&self, kind: ErrorKind, pos: usize) -> Error {
        Error {
            kind,
            offset: self.base + pos as u64,
        }
    }

    fn check_token(&self) -> Result<(), Error> {
        if self.token.len() > self.opt.max_token {
            Err(self.err(ErrorKind::TokenLimit))
        } else {
            Ok(())
        }
    }

    fn push_frame(&mut self, f: Frame) -> Result<(), Error> {
        if self.stack.len() >= self.opt.max_depth {
            return Err(self.err(ErrorKind::DepthLimit));
        }
        self.stack.push(f);
        Ok(())
    }

    fn after_value(&mut self) {
        self.state = match self.stack.last() {
            None => {
                self.seen_top = true;
                State::Top
            }
            Some(Frame::Obj) => State::ObjAfterValue,
            Some(Frame::Arr) => State::ArrAfterValue,
        };
    }

    fn emit_string(&mut self, events: &mut Vec<Event>) {
        let bytes = std::mem::take(&mut self.token);
        // The token only ever receives ASCII, validated UTF-8 sequences, and
        // escape-decoded chars, so it is always valid UTF-8.
        let s = String::from_utf8(bytes).expect("token is validated UTF-8");
        if self.str_is_key {
            events.push(Event::Key(s));
            self.state = State::Colon;
        } else {
            events.push(Event::Str(s));
            self.after_value();
        }
    }

    fn finish_number(&mut self, events: &mut Vec<Event>) {
        let bytes = std::mem::take(&mut self.token);
        // Number tokens only contain ASCII by construction.
        let s = String::from_utf8(bytes).expect("number token is ASCII");
        events.push(Event::Number(s));
        self.after_value();
    }

    #[inline]
    fn skip_ws(&mut self) {
        while self.pos < self.buf.len() {
            match self.buf[self.pos] {
                b' ' | b'\t' | b'\n' | b'\r' => self.pos += 1,
                _ => break,
            }
        }
    }

    /// Consume as much of `buf` as possible, emitting completed events.
    /// Stops when more input is required; every byte is consumed at most once.
    fn run(&mut self, events: &mut Vec<Event>) -> Result<(), Error> {
        'outer: loop {
            match self.state {
                State::Value => {
                    self.skip_ws();
                    if self.pos >= self.buf.len() {
                        break 'outer;
                    }
                    match self.buf[self.pos] {
                        b'{' => {
                            self.push_frame(Frame::Obj)?;
                            self.pos += 1;
                            events.push(Event::StartObject);
                            self.state = State::KeyOrEnd;
                        }
                        b'[' => {
                            self.push_frame(Frame::Arr)?;
                            self.pos += 1;
                            events.push(Event::StartArray);
                            self.state = State::ArrValueOrEnd;
                        }
                        b'"' => {
                            self.pos += 1;
                            self.str_is_key = false;
                            self.token.clear();
                            self.state = State::InString;
                        }
                        b't' => {
                            self.pos += 1;
                            self.kw = Kw::True;
                            self.kw_pos = 1;
                            self.state = State::Keyword;
                        }
                        b'f' => {
                            self.pos += 1;
                            self.kw = Kw::False;
                            self.kw_pos = 1;
                            self.state = State::Keyword;
                        }
                        b'n' => {
                            self.pos += 1;
                            self.kw = Kw::Null;
                            self.kw_pos = 1;
                            self.state = State::Keyword;
                        }
                        b'-' | b'0'..=b'9' => {
                            self.token.clear();
                            self.num = Num::Start;
                            self.state = State::Number;
                        }
                        _ => return Err(self.err(ErrorKind::UnexpectedChar)),
                    }
                }
                State::KeyOrEnd => {
                    self.skip_ws();
                    if self.pos >= self.buf.len() {
                        break 'outer;
                    }
                    match self.buf[self.pos] {
                        b'}' => {
                            self.pos += 1;
                            self.stack.pop();
                            events.push(Event::EndObject);
                            self.after_value();
                        }
                        b'"' => {
                            self.pos += 1;
                            self.str_is_key = true;
                            self.token.clear();
                            self.state = State::InString;
                        }
                        _ => return Err(self.err(ErrorKind::UnexpectedChar)),
                    }
                }
                State::Key => {
                    self.skip_ws();
                    if self.pos >= self.buf.len() {
                        break 'outer;
                    }
                    if self.buf[self.pos] == b'"' {
                        self.pos += 1;
                        self.str_is_key = true;
                        self.token.clear();
                        self.state = State::InString;
                    } else {
                        return Err(self.err(ErrorKind::UnexpectedChar));
                    }
                }
                State::Colon => {
                    self.skip_ws();
                    if self.pos >= self.buf.len() {
                        break 'outer;
                    }
                    if self.buf[self.pos] == b':' {
                        self.pos += 1;
                        self.state = State::Value;
                    } else {
                        return Err(self.err(ErrorKind::UnexpectedChar));
                    }
                }
                State::ObjAfterValue => {
                    self.skip_ws();
                    if self.pos >= self.buf.len() {
                        break 'outer;
                    }
                    match self.buf[self.pos] {
                        b',' => {
                            self.pos += 1;
                            self.state = State::Key;
                        }
                        b'}' => {
                            self.pos += 1;
                            self.stack.pop();
                            events.push(Event::EndObject);
                            self.after_value();
                        }
                        _ => return Err(self.err(ErrorKind::UnexpectedChar)),
                    }
                }
                State::ArrValueOrEnd => {
                    self.skip_ws();
                    if self.pos >= self.buf.len() {
                        break 'outer;
                    }
                    if self.buf[self.pos] == b']' {
                        self.pos += 1;
                        self.stack.pop();
                        events.push(Event::EndArray);
                        self.after_value();
                    } else {
                        self.state = State::Value;
                    }
                }
                State::ArrAfterValue => {
                    self.skip_ws();
                    if self.pos >= self.buf.len() {
                        break 'outer;
                    }
                    match self.buf[self.pos] {
                        b',' => {
                            self.pos += 1;
                            self.state = State::Value;
                        }
                        b']' => {
                            self.pos += 1;
                            self.stack.pop();
                            events.push(Event::EndArray);
                            self.after_value();
                        }
                        _ => return Err(self.err(ErrorKind::UnexpectedChar)),
                    }
                }
                State::Top => {
                    self.skip_ws();
                    if self.pos >= self.buf.len() {
                        break 'outer;
                    }
                    if self.seen_top && !self.opt.allow_multiple_top_level {
                        return Err(self.err(ErrorKind::TrailingData));
                    }
                    self.state = State::Value;
                }
                State::Keyword => {
                    let lit = self.kw.literal();
                    while self.kw_pos < lit.len() {
                        if self.pos >= self.buf.len() {
                            break 'outer;
                        }
                        if self.buf[self.pos] != lit[self.kw_pos] {
                            return Err(self.err(ErrorKind::UnexpectedChar));
                        }
                        self.pos += 1;
                        self.kw_pos += 1;
                    }
                    events.push(match self.kw {
                        Kw::True => Event::Bool(true),
                        Kw::False => Event::Bool(false),
                        Kw::Null => Event::Null,
                    });
                    self.after_value();
                }
                State::Number => {
                    let mut need_more = true;
                    while self.pos < self.buf.len() {
                        let b = self.buf[self.pos];
                        match num_step(self.num, b) {
                            NumStep::Next(ns) => {
                                self.num = ns;
                                self.token.push(b);
                                self.pos += 1;
                            }
                            NumStep::End => {
                                self.check_token()?;
                                self.finish_number(events);
                                need_more = false;
                                break;
                            }
                            NumStep::Invalid => {
                                return Err(self.err(ErrorKind::InvalidNumber));
                            }
                        }
                    }
                    self.check_token()?;
                    if need_more {
                        break 'outer;
                    }
                }
                State::InString => {
                    let len = self.buf.len();
                    let run = self.pos;
                    let mut i = self.pos;
                    let mut handled = false;
                    while i < len {
                        let b = self.buf[i];
                        if b == b'"' || b == b'\\' {
                            self.token.extend_from_slice(&self.buf[run..i]);
                            self.check_token()?;
                            self.pos = i + 1;
                            if b == b'"' {
                                self.emit_string(events);
                            } else {
                                self.state = State::Escape;
                            }
                            handled = true;
                            break;
                        } else if b < 0x20 {
                            return Err(self.err_at(ErrorKind::ControlCharInString, i));
                        } else if b < 0x80 {
                            i += 1;
                        } else {
                            match utf8_check(&self.buf[i..]) {
                                Utf8::Valid(n) => i += n,
                                Utf8::Incomplete => {
                                    self.token.extend_from_slice(&self.buf[run..i]);
                                    self.pos = i;
                                    self.check_token()?;
                                    break 'outer;
                                }
                                Utf8::Invalid => {
                                    return Err(self.err_at(ErrorKind::InvalidUtf8, i));
                                }
                            }
                        }
                    }
                    if !handled {
                        // Buffer exhausted inside the string; keep the partial
                        // token and wait for more input.
                        self.token.extend_from_slice(&self.buf[run..i]);
                        self.pos = i;
                        self.check_token()?;
                        break 'outer;
                    }
                    self.check_token()?;
                }
                State::Escape => {
                    if self.pos >= self.buf.len() {
                        break 'outer;
                    }
                    let b = self.buf[self.pos];
                    match b {
                        b'"' => self.token.push(b'"'),
                        b'\\' => self.token.push(b'\\'),
                        b'/' => self.token.push(b'/'),
                        b'b' => self.token.push(0x08),
                        b'f' => self.token.push(0x0C),
                        b'n' => self.token.push(b'\n'),
                        b'r' => self.token.push(b'\r'),
                        b't' => self.token.push(b'\t'),
                        b'u' => {
                            self.pos += 1;
                            self.uni_val = 0;
                            self.uni_left = 4;
                            self.state = State::Unicode;
                            continue 'outer;
                        }
                        _ => return Err(self.err(ErrorKind::InvalidEscape)),
                    }
                    self.pos += 1;
                    self.check_token()?;
                    self.state = State::InString;
                }
                State::EscapePairSlash => {
                    if self.pos >= self.buf.len() {
                        break 'outer;
                    }
                    if self.buf[self.pos] != b'\\' {
                        return Err(self.err(ErrorKind::LoneSurrogate));
                    }
                    self.pos += 1;
                    self.state = State::EscapePairU;
                }
                State::EscapePairU => {
                    if self.pos >= self.buf.len() {
                        break 'outer;
                    }
                    if self.buf[self.pos] != b'u' {
                        return Err(self.err(ErrorKind::LoneSurrogate));
                    }
                    self.pos += 1;
                    self.uni_val = 0;
                    self.uni_left = 4;
                    self.state = State::Unicode;
                }
                State::Unicode => {
                    while self.uni_left > 0 {
                        if self.pos >= self.buf.len() {
                            break 'outer;
                        }
                        match hex_val(self.buf[self.pos]) {
                            Some(d) => {
                                self.uni_val = (self.uni_val << 4) | d;
                                self.uni_left -= 1;
                                self.pos += 1;
                            }
                            None => return Err(self.err(ErrorKind::InvalidUnicodeEscape)),
                        }
                    }
                    let v = self.uni_val;
                    if let Some(hi) = self.uni_high.take() {
                        if !(0xDC00..=0xDFFF).contains(&v) {
                            return Err(self.err(ErrorKind::LoneSurrogate));
                        }
                        let c = 0x10000 + ((hi - 0xD800) << 10) + (v - 0xDC00);
                        push_char(&mut self.token, c);
                    } else if (0xD800..=0xDBFF).contains(&v) {
                        self.uni_high = Some(v);
                        self.state = State::EscapePairSlash;
                        continue 'outer;
                    } else if (0xDC00..=0xDFFF).contains(&v) {
                        return Err(self.err(ErrorKind::LoneSurrogate));
                    } else {
                        push_char(&mut self.token, v);
                    }
                    self.check_token()?;
                    self.state = State::InString;
                }
            }
        }
        Ok(())
    }
}
