use crate::error::{ErrorKind, ParseError};
use crate::value::{Attribute, Message, Value, ValueKind};

/// Limits that keep parser auxiliary state bounded and deterministic.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Options {
    /// Maximum nested container/attribute depth.
    pub max_depth: usize,
    /// Maximum bytes retained for one type header line before CRLF.
    pub max_header_bytes: usize,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            max_depth: 2048,
            max_header_bytes: 8192,
        }
    }
}

impl Options {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn max_depth(mut self, max_depth: usize) -> Self {
        self.max_depth = max_depth.max(1);
        self
    }

    pub fn max_header_bytes(mut self, max_header_bytes: usize) -> Self {
        self.max_header_bytes = max_header_bytes.max(64);
        self
    }
}

/// One output item from a [`Parser::feed`] call, in stream order.
#[derive(Debug, Clone, PartialEq)]
pub enum Event {
    /// A complete top-level message.
    Message(Message),
    /// A located malformed frame; the parser has already attempted resync.
    Error(ParseError),
}

impl Event {
    pub fn message(self) -> Option<Message> {
        match self {
            Event::Message(message) => Some(message),
            Event::Error(_) => None,
        }
    }

    pub fn error(self) -> Option<ParseError> {
        match self {
            Event::Message(_) => None,
            Event::Error(error) => Some(error),
        }
    }
}

/// All events produced while consuming one input chunk.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct PushReport {
    pub events: Vec<Event>,
}

impl PushReport {
    pub fn messages(&self) -> impl Iterator<Item = &Message> {
        self.events.iter().filter_map(Event::as_message_ref)
    }

    pub fn errors(&self) -> impl Iterator<Item = &ParseError> {
        self.events.iter().filter_map(Event::as_error_ref)
    }

    pub fn into_messages(self) -> Vec<Message> {
        self.events.into_iter().filter_map(Event::message).collect()
    }

    pub fn into_errors(self) -> Vec<ParseError> {
        self.events.into_iter().filter_map(Event::error).collect()
    }

    pub fn has_error(&self) -> bool {
        self.events.iter().any(Event::is_error)
    }
}

impl Event {
    fn as_message_ref(&self) -> Option<&Message> {
        match self {
            Event::Message(message) => Some(message),
            Event::Error(_) => None,
        }
    }

    fn as_error_ref(&self) -> Option<&ParseError> {
        match self {
            Event::Message(_) => None,
            Event::Error(error) => Some(error),
        }
    }

    fn is_error(&self) -> bool {
        matches!(self, Event::Error(_))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FrameType {
    Array,
    Map,
    Set,
    Push,
    Attributes,
}

#[derive(Debug)]
struct Frame {
    kind: FrameType,
    remaining: u64,
    children: Vec<Value>,
    has_prefix: bool,
}

#[derive(Debug)]
struct BulkState {
    kind: BulkKind,
    start_offset: u64,
    remaining: u64,
    data: Vec<u8>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BulkKind {
    Bulk,
    Verbatim,
}

#[derive(Debug, Clone, Copy)]
enum Mode {
    Header,
    BulkPayload,
    BulkEndCr,
    BulkEndLf,
    ResyncLine,
    ResyncTo(u64),
}

/// Incremental RESP3 parser.
///
/// Feed arbitrary byte chunks in connection order. A chunk may end at any
/// byte boundary; the parser retains only incomplete header state and the
/// currently assembling bulk payload. Completed messages are returned once
/// through [`Event::Message`].
#[derive(Debug)]
pub struct Parser {
    options: Options,
    offset: u64,
    mode: Mode,
    line: Vec<u8>,
    line_start: u64,
    stack: Vec<Frame>,
    pending_attributes: Vec<Attribute>,
    frame_prefixes: Vec<Vec<Attribute>>,
    root_start: Option<u64>,
    bulk: Option<BulkState>,
    finished: bool,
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

    pub fn with_options(options: Options) -> Self {
        Self {
            options,
            offset: 0,
            mode: Mode::Header,
            line: Vec::with_capacity(64),
            line_start: 0,
            stack: Vec::new(),
            pending_attributes: Vec::new(),
            frame_prefixes: Vec::new(),
            root_start: None,
            bulk: None,
            finished: false,
        }
    }

    pub fn options(&self) -> &Options {
        &self.options
    }

    /// Total number of bytes accepted by all [`Parser::feed`] calls.
    pub fn stream_offset(&self) -> u64 {
        self.offset
    }

    /// Feed one arbitrary chunk and return all ordered events produced.
    pub fn feed(&mut self, chunk: &[u8]) -> PushReport {
        let mut events = Vec::new();
        if !chunk.is_empty() && !self.finished {
            self.process_chunk(chunk, &mut events);
        }
        PushReport { events }
    }

    /// Check that the stream ended at a complete frame boundary.
    ///
    /// Malformed frames already reported by [`Parser::feed`] are not repeated.
    /// A still-open valid frame produces [`ErrorKind::Truncated`].
    pub fn finish(&mut self) -> Result<(), ParseError> {
        if self.finished {
            return Ok(());
        }
        self.finished = true;
        let open_frame = !self.stack.is_empty()
            || self.bulk.is_some()
            || matches!(
                self.mode,
                Mode::BulkPayload | Mode::BulkEndCr | Mode::BulkEndLf
            )
            || (!self.line.is_empty() && matches!(self.mode, Mode::Header));
        if open_frame {
            let expected = if self.bulk.is_some() {
                "bulk payload and CRLF"
            } else if !self.stack.is_empty() {
                "remaining container children"
            } else {
                "RESP header line"
            };
            let frame_start = self.root_start.unwrap_or(self.line_start);
            return Err(ParseError::new(
                ErrorKind::Truncated { expected },
                self.offset,
                frame_start,
                None,
            ));
        }
        Ok(())
    }

    /// Approximate parser-owned auxiliary capacity in bytes.
    ///
    /// This excludes decoded message values and the currently accumulating
    /// bulk payload, because those are application-visible message data.
    pub fn auxiliary_bytes(&self) -> usize {
        let frame_stack = self.stack.capacity() * core::mem::size_of::<Frame>();
        let line = self.line.capacity();
        let attributes = self.pending_attributes.capacity() * core::mem::size_of::<Attribute>();
        let prefix_headers =
            self.frame_prefixes.capacity() * core::mem::size_of::<Vec<Attribute>>();
        let prefix_data = self
            .frame_prefixes
            .iter()
            .map(|prefix| prefix.capacity() * core::mem::size_of::<Attribute>())
            .sum::<usize>();
        let parser_state = core::mem::size_of::<Self>();
        frame_stack + line + attributes + prefix_headers + prefix_data + parser_state
    }

    pub fn current_bulk_buffer_bytes(&self) -> usize {
        self.bulk
            .as_ref()
            .map(|bulk| bulk.data.capacity())
            .unwrap_or(0)
    }
}

fn parse_u64_digits(content: &[u8]) -> Result<u64, &'static str> {
    if content.is_empty() {
        return Err("missing digits");
    }
    if content.iter().any(|byte| !byte.is_ascii_digit()) {
        return Err("non-digit character");
    }
    if content.len() > 1 && content[0] == b'0' {
        return Err("leading zero");
    }
    let mut value = 0u64;
    for byte in content {
        value = value
            .checked_mul(10)
            .and_then(|current| current.checked_add(u64::from(byte - b'0')))
            .ok_or("value overflow")?;
    }
    Ok(value)
}

fn parse_i64_line(content: &[u8]) -> Result<i64, &'static str> {
    let (negative, digits) = match content.split_first() {
        Some((&b'-', rest)) => (true, rest),
        _ => (false, content),
    };
    let unsigned = parse_u64_digits(digits)?;
    if !negative {
        i64::try_from(unsigned).map_err(|_| "integer overflow")
    } else if unsigned == i64::MIN.unsigned_abs() {
        Ok(i64::MIN)
    } else if unsigned > i64::MAX as u64 + 1 {
        Err("integer overflow")
    } else {
        Ok(-(unsigned as i64))
    }
}

fn parse_double_line(content: &[u8]) -> Result<f64, &'static str> {
    let text = std::str::from_utf8(content).map_err(|_| "non-UTF8 number")?;
    text.parse::<f64>()
        .map_err(|_| "invalid floating-point number")
}

fn validate_big_number(content: &[u8]) -> bool {
    let digits = content.strip_prefix(b"-").unwrap_or(content);
    !digits.is_empty()
        && digits.iter().all(u8::is_ascii_digit)
        && (digits.len() == 1 || digits[0] != b'0')
}

fn split_verbatim(data: &[u8]) -> Result<(Vec<u8>, Vec<u8>), ErrorKind> {
    let colon = data
        .iter()
        .position(|&byte| byte == b':')
        .ok_or(ErrorKind::InvalidVerbatimPrefix)?;
    if colon == 0 {
        return Err(ErrorKind::InvalidVerbatimPrefix);
    }
    Ok((data[..colon].to_vec(), data[colon + 1..].to_vec()))
}

struct Cursor<'a> {
    data: &'a [u8],
    pos: usize,
    base: u64,
}

impl<'a> Cursor<'a> {
    fn new(data: &'a [u8], base: u64) -> Self {
        Self { data, pos: 0, base }
    }

    fn abs(&self) -> u64 {
        self.base + self.pos as u64
    }

    fn remaining(&self) -> &'a [u8] {
        &self.data[self.pos..]
    }

    fn advance(&mut self, count: usize) {
        self.pos += count;
    }

    fn take(&mut self, count: usize) -> &'a [u8] {
        let start = self.pos;
        self.pos += count;
        &self.data[start..self.pos]
    }

    fn peek(&self) -> Option<u8> {
        self.data.get(self.pos).copied()
    }
}

impl Parser {
    fn process_chunk(&mut self, chunk: &[u8], events: &mut Vec<Event>) {
        let base = self.offset;
        let mut cursor = Cursor::new(chunk, base);
        while cursor.pos < chunk.len() {
            match self.mode {
                Mode::Header => self.parse_header_line(&mut cursor, events),
                Mode::BulkPayload => self.parse_bulk_payload(&mut cursor),
                Mode::BulkEndCr => self.parse_bulk_end_cr(&mut cursor, events),
                Mode::BulkEndLf => self.parse_bulk_end_lf(&mut cursor, events),
                Mode::ResyncLine => self.parse_resync_line(&mut cursor),
                Mode::ResyncTo(target) => self.parse_resync_to(&mut cursor, target),
            }
        }
        self.offset = base + chunk.len() as u64;
    }

    fn report_error(
        &self,
        events: &mut Vec<Event>,
        kind: ErrorKind,
        offset: u64,
        resume_offset: Option<u64>,
    ) {
        let frame_start = self.root_start.unwrap_or(offset);
        events.push(Event::Error(ParseError::new(
            kind,
            offset,
            frame_start,
            resume_offset,
        )));
    }

    fn recover_state(&mut self, mode: Mode) {
        self.stack.clear();
        self.pending_attributes.clear();
        self.frame_prefixes.clear();
        self.root_start = None;
        self.bulk = None;
        self.line.clear();
        self.mode = mode;
    }

    fn fail(
        &mut self,
        events: &mut Vec<Event>,
        kind: ErrorKind,
        offset: u64,
        resume_offset: Option<u64>,
    ) {
        self.report_error(events, kind, offset, resume_offset);
        let mode = match resume_offset {
            Some(target) => Mode::ResyncTo(target),
            None => Mode::Header,
        };
        self.recover_state(mode);
    }

    fn parse_header_line(&mut self, cursor: &mut Cursor<'_>, events: &mut Vec<Event>) {
        if self.line.is_empty() {
            self.line_start = cursor.abs();
        }
        let remaining = cursor.remaining();
        match remaining.iter().position(|&byte| byte == b'\n') {
            Some(relative) => {
                let line_feed_offset = cursor.abs() + relative as u64;
                self.line.extend_from_slice(cursor.take(relative));
                cursor.advance(1);
                let end_offset = cursor.abs();
                let had_cr = self.line.last() == Some(&b'\r');
                if had_cr {
                    self.line.pop();
                }
                let line = core::mem::take(&mut self.line);
                let line_start = self.line_start;
                if !had_cr {
                    self.fail(events, ErrorKind::InvalidLineEnding, line_feed_offset, None);
                    return;
                }
                if line.is_empty() {
                    self.fail(
                        events,
                        ErrorKind::InvalidMarker { byte: 0 },
                        line_start,
                        None,
                    );
                    return;
                }
                self.parse_header(&line, line_start, end_offset, events);
            }
            None => {
                let available = self
                    .options
                    .max_header_bytes
                    .saturating_sub(self.line.len());
                if remaining.len() > available {
                    let error_offset = self.line_start + self.options.max_header_bytes as u64;
                    self.report_error(
                        events,
                        ErrorKind::HeaderTooLong {
                            limit: self.options.max_header_bytes,
                        },
                        error_offset,
                        None,
                    );
                    cursor.advance(remaining.len());
                    self.recover_state(Mode::ResyncLine);
                } else {
                    self.line.extend_from_slice(remaining);
                    cursor.advance(remaining.len());
                }
            }
        }
    }

    fn parse_count_or_fail(
        &mut self,
        content: &[u8],
        offset: u64,
        events: &mut Vec<Event>,
    ) -> Option<u64> {
        match parse_u64_digits(content) {
            Ok(count) => Some(count),
            Err(reason) => {
                self.fail(events, ErrorKind::InvalidNumber { reason }, offset, None);
                None
            }
        }
    }

    fn open_frame(
        &mut self,
        kind: FrameType,
        count: u64,
        multiplier: u64,
        line_start: u64,
        end_offset: u64,
        events: &mut Vec<Event>,
    ) {
        let remaining = match count.checked_mul(multiplier) {
            Some(remaining) => remaining,
            None => {
                self.fail(events, ErrorKind::CountOverflow, line_start, None);
                return;
            }
        };
        let depth = self.stack.len() + 1;
        if depth > self.options.max_depth {
            self.fail(events, ErrorKind::DepthLimit { depth }, line_start, None);
            return;
        }
        let prefix_attributes =
            if kind == FrameType::Attributes || self.pending_attributes.is_empty() {
                None
            } else {
                Some(core::mem::take(&mut self.pending_attributes))
            };
        if remaining == 0 {
            match kind {
                FrameType::Attributes => {
                    self.pending_attributes = Vec::new();
                    self.mode = Mode::Header;
                }
                FrameType::Array => {
                    let mut value = Value::new(ValueKind::Array(Vec::new()));
                    if let Some(attributes) = prefix_attributes {
                        value.attributes = attributes;
                    }
                    self.complete_value(value, end_offset, events);
                }
                FrameType::Map => {
                    let mut value = Value::new(ValueKind::Map(Vec::new()));
                    if let Some(attributes) = prefix_attributes {
                        value.attributes = attributes;
                    }
                    self.complete_value(value, end_offset, events);
                }
                FrameType::Set => {
                    let mut value = Value::new(ValueKind::Set(Vec::new()));
                    if let Some(attributes) = prefix_attributes {
                        value.attributes = attributes;
                    }
                    self.complete_value(value, end_offset, events);
                }
                FrameType::Push => {
                    let mut value = Value::new(ValueKind::Push(Vec::new()));
                    if let Some(attributes) = prefix_attributes {
                        value.attributes = attributes;
                    }
                    self.complete_value(value, end_offset, events);
                }
            }
            return;
        }
        self.stack.push(Frame {
            kind,
            remaining,
            children: Vec::new(),
            has_prefix: prefix_attributes.is_some(),
        });
        if let Some(attributes) = prefix_attributes {
            self.frame_prefixes.push(attributes);
        }
        self.mode = Mode::Header;
    }

    fn parse_header(
        &mut self,
        line: &[u8],
        line_start: u64,
        end_offset: u64,
        events: &mut Vec<Event>,
    ) {
        if self.stack.is_empty() && self.root_start.is_none() {
            self.root_start = Some(line_start);
        }
        let marker = line[0];
        let content = &line[1..];
        let content_offset = line_start + 1;
        match marker {
            b'+' => self.complete_value(
                Value::new(ValueKind::SimpleString(content.to_vec())),
                end_offset,
                events,
            ),
            b'-' => self.complete_value(
                Value::new(ValueKind::Error(content.to_vec())),
                end_offset,
                events,
            ),
            b':' => match parse_i64_line(content) {
                Ok(value) => self.complete_value(Value::integer(value), end_offset, events),
                Err(reason) => self.fail(
                    events,
                    ErrorKind::InvalidNumber { reason },
                    content_offset,
                    None,
                ),
            },
            b',' => match parse_double_line(content) {
                Ok(value) => {
                    self.complete_value(Value::new(ValueKind::Double(value)), end_offset, events)
                }
                Err(reason) => self.fail(
                    events,
                    ErrorKind::InvalidNumber { reason },
                    content_offset,
                    None,
                ),
            },
            b'#' => match content {
                b"t" => {
                    self.complete_value(Value::new(ValueKind::Boolean(true)), end_offset, events)
                }
                b"f" => {
                    self.complete_value(Value::new(ValueKind::Boolean(false)), end_offset, events)
                }
                _ => self.fail(
                    events,
                    ErrorKind::InvalidNumber {
                        reason: "boolean must be t or f",
                    },
                    content_offset,
                    None,
                ),
            },
            b'(' => {
                if validate_big_number(content) {
                    self.complete_value(
                        Value::new(ValueKind::BigNumber(content.to_vec())),
                        end_offset,
                        events,
                    );
                } else {
                    self.fail(
                        events,
                        ErrorKind::InvalidNumber {
                            reason: "invalid big number",
                        },
                        content_offset,
                        None,
                    );
                }
            }
            b'_' => {
                if content.is_empty() {
                    self.complete_value(Value::new(ValueKind::Null), end_offset, events);
                } else {
                    self.fail(
                        events,
                        ErrorKind::InvalidNumber {
                            reason: "null line must be empty",
                        },
                        content_offset,
                        None,
                    );
                }
            }
            b'*' => {
                let Some(count) = self.parse_count_or_fail(content, content_offset, events) else {
                    return;
                };
                self.open_frame(FrameType::Array, count, 1, line_start, end_offset, events);
            }
            b'~' => {
                let Some(count) = self.parse_count_or_fail(content, content_offset, events) else {
                    return;
                };
                self.open_frame(FrameType::Set, count, 1, line_start, end_offset, events);
            }
            b'>' => {
                let Some(count) = self.parse_count_or_fail(content, content_offset, events) else {
                    return;
                };
                self.open_frame(FrameType::Push, count, 1, line_start, end_offset, events);
            }
            b'%' => {
                let Some(count) = self.parse_count_or_fail(content, content_offset, events) else {
                    return;
                };
                self.open_frame(FrameType::Map, count, 2, line_start, end_offset, events);
            }
            b'|' => {
                let Some(count) = self.parse_count_or_fail(content, content_offset, events) else {
                    return;
                };
                self.open_frame(
                    FrameType::Attributes,
                    count,
                    2,
                    line_start,
                    end_offset,
                    events,
                );
            }
            b'$' => {
                if content == b"-1" {
                    self.complete_value(Value::new(ValueKind::Null), end_offset, events);
                    return;
                }
                let Some(length) = self.parse_count_or_fail(content, content_offset, events) else {
                    return;
                };
                self.bulk = Some(BulkState {
                    kind: BulkKind::Bulk,
                    start_offset: end_offset,
                    remaining: length,
                    data: Vec::new(),
                });
                self.mode = Mode::BulkPayload;
            }
            b'=' => {
                let Some(length) = self.parse_count_or_fail(content, content_offset, events) else {
                    return;
                };
                self.bulk = Some(BulkState {
                    kind: BulkKind::Verbatim,
                    start_offset: end_offset,
                    remaining: length,
                    data: Vec::new(),
                });
                self.mode = Mode::BulkPayload;
            }
            _ => self.fail(
                events,
                ErrorKind::InvalidMarker { byte: marker },
                line_start,
                None,
            ),
        }
    }
}

impl Parser {
    fn parse_bulk_payload(&mut self, cursor: &mut Cursor<'_>) {
        let Some(bulk) = self.bulk.as_mut() else {
            self.mode = Mode::Header;
            return;
        };
        if bulk.remaining == 0 {
            self.mode = Mode::BulkEndCr;
            return;
        }
        let available = cursor.remaining().len() as u64;
        let take = bulk.remaining.min(available) as usize;
        if take == 1 {
            let byte = cursor.peek().expect("bulk payload has one byte");
            cursor.advance(1);
            bulk.data.push(byte);
        } else {
            let part = cursor.take(take);
            bulk.data.extend_from_slice(part);
        }
        bulk.remaining -= take as u64;
        if bulk.remaining == 0 {
            self.mode = Mode::BulkEndCr;
        }
    }

    fn parse_bulk_end_cr(&mut self, cursor: &mut Cursor<'_>, events: &mut Vec<Event>) {
        let Some(byte) = cursor.peek() else {
            return;
        };
        if byte != b'\r' {
            let offset = cursor.abs();
            self.fail(
                events,
                ErrorKind::InvalidBulkEnding,
                offset,
                Some(offset + 2),
            );
            return;
        }
        cursor.advance(1);
        self.mode = Mode::BulkEndLf;
    }

    fn parse_bulk_end_lf(&mut self, cursor: &mut Cursor<'_>, events: &mut Vec<Event>) {
        if cursor.peek() != Some(b'\n') {
            let offset = cursor.abs();
            self.fail(
                events,
                ErrorKind::InvalidBulkEnding,
                offset,
                Some(offset + 1),
            );
            return;
        }
        cursor.advance(1);
        let Some(bulk) = self.bulk.take() else {
            self.mode = Mode::Header;
            return;
        };
        self.mode = Mode::Header;
        let value = match bulk.kind {
            BulkKind::Bulk => Value::new(ValueKind::BulkString(bulk.data)),
            BulkKind::Verbatim => match split_verbatim(&bulk.data) {
                Ok((encoding, text)) => Value::new(ValueKind::VerbatimString { encoding, text }),
                Err(kind) => {
                    self.fail(events, kind, bulk.start_offset, None);
                    return;
                }
            },
        };
        self.complete_value(value, cursor.abs(), events);
    }

    fn parse_resync_line(&mut self, cursor: &mut Cursor<'_>) {
        let remaining = cursor.remaining();
        match remaining.iter().position(|&byte| byte == b'\n') {
            Some(relative) => {
                cursor.advance(relative + 1);
                self.mode = Mode::Header;
            }
            None => cursor.advance(remaining.len()),
        }
    }

    fn parse_resync_to(&mut self, cursor: &mut Cursor<'_>, target: u64) {
        let current = cursor.abs();
        if target <= current {
            self.mode = Mode::Header;
            return;
        }
        let skip = (target - current).min(cursor.remaining().len() as u64) as usize;
        cursor.advance(skip);
        if cursor.abs() >= target {
            self.mode = Mode::Header;
        }
    }

    fn complete_value(&mut self, mut value: Value, end_offset: u64, events: &mut Vec<Event>) {
        if !self.pending_attributes.is_empty() {
            value.attributes = core::mem::take(&mut self.pending_attributes);
        }
        let Some(frame) = self.stack.last_mut() else {
            let start = self.root_start.take().unwrap_or(end_offset);
            events.push(Event::Message(Message::new(value, start, end_offset)));
            self.mode = Mode::Header;
            return;
        };
        frame.children.push(value);
        frame.remaining -= 1;
        if frame.remaining > 0 {
            self.mode = Mode::Header;
            return;
        }
        let completed = self.stack.pop().expect("frame was present");
        if completed.kind == FrameType::Attributes {
            let mut attributes = Vec::with_capacity(completed.children.len() / 2);
            let mut children = completed.children.into_iter();
            while let Some(key) = children.next() {
                let Some(value) = children.next() else { break };
                attributes.push(Attribute::new(key, value));
            }
            self.pending_attributes = attributes;
            self.mode = Mode::Header;
            return;
        }
        let prefix_attributes = if completed.has_prefix {
            self.frame_prefixes.pop().unwrap_or_default()
        } else {
            Vec::new()
        };
        let kind = match completed.kind {
            FrameType::Array => ValueKind::Array(completed.children),
            FrameType::Set => ValueKind::Set(completed.children),
            FrameType::Push => ValueKind::Push(completed.children),
            FrameType::Map => {
                let mut entries = Vec::with_capacity(completed.children.len() / 2);
                let mut children = completed.children.into_iter();
                while let Some(key) = children.next() {
                    let Some(value) = children.next() else { break };
                    entries.push((key, value));
                }
                ValueKind::Map(entries)
            }
            FrameType::Attributes => unreachable!("attribute frames are handled above"),
        };
        let mut container = Value::new(kind);
        container.attributes = prefix_attributes;
        self.complete_value(container, end_offset, events);
    }
}
