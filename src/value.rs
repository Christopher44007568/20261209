use core::fmt;

/// One key/value pair in a RESP3 attribute section.
#[derive(Debug, Clone, PartialEq)]
pub struct Attribute {
    pub key: Value,
    pub value: Value,
}

impl Attribute {
    pub fn new(key: Value, value: Value) -> Self {
        Self { key, value }
    }
}

/// The decoded payload of a RESP3 value.
#[derive(Debug, Clone, PartialEq)]
pub enum ValueKind {
    /// `+simple string`; bytes are preserved because RESP strings may be
    /// used for binary-safe protocol fields.
    SimpleString(Vec<u8>),
    /// `-error`; Redis-style error text is preserved as bytes.
    Error(Vec<u8>),
    /// `:signed 64-bit integer`.
    Integer(i64),
    /// `,double`.
    Double(f64),
    /// `#t` or `#f`.
    Boolean(bool),
    /// `(arbitrary-precision integer text)`.
    BigNumber(Vec<u8>),
    /// `$length` bulk string, including `$0` and binary payloads.
    BulkString(Vec<u8>),
    /// `=length` verbatim string with its short encoding prefix.
    VerbatimString { encoding: Vec<u8>, text: Vec<u8> },
    /// `_` null.
    Null,
    /// `*count` array.
    Array(Vec<Value>),
    /// `%count` map with count key/value pairs.
    Map(Vec<(Value, Value)>),
    /// `~count` set.
    Set(Vec<Value>),
    /// `>count` push message.
    Push(Vec<Value>),
}

/// A complete RESP3 value with optional attributes attached by a `|count`
/// section immediately before it.
#[derive(Debug, Clone, PartialEq)]
pub struct Value {
    pub kind: ValueKind,
    pub attributes: Vec<Attribute>,
}

impl Value {
    pub fn new(kind: ValueKind) -> Self {
        Self {
            kind,
            attributes: Vec::new(),
        }
    }

    pub fn integer(value: i64) -> Self {
        Self::new(ValueKind::Integer(value))
    }

    pub fn bulk(bytes: impl Into<Vec<u8>>) -> Self {
        Self::new(ValueKind::BulkString(bytes.into()))
    }

    pub fn simple(bytes: impl Into<Vec<u8>>) -> Self {
        Self::new(ValueKind::SimpleString(bytes.into()))
    }

    pub fn array(items: Vec<Value>) -> Self {
        Self::new(ValueKind::Array(items))
    }

    pub fn push(items: Vec<Value>) -> Self {
        Self::new(ValueKind::Push(items))
    }

    pub fn with_attributes(mut self, attributes: Vec<Attribute>) -> Self {
        self.attributes = attributes;
        self
    }

    /// Return the bytes of string-like variants, including errors and bulk.
    pub fn as_bytes(&self) -> Option<&[u8]> {
        match &self.kind {
            ValueKind::SimpleString(bytes)
            | ValueKind::Error(bytes)
            | ValueKind::BigNumber(bytes)
            | ValueKind::BulkString(bytes) => Some(bytes),
            ValueKind::VerbatimString { text, .. } => Some(text),
            _ => None,
        }
    }

    pub fn as_utf8(&self) -> Result<&str, std::str::Utf8Error> {
        std::str::from_utf8(self.as_bytes().unwrap_or_default())
    }

    pub fn as_integer(&self) -> Option<i64> {
        match self.kind {
            ValueKind::Integer(value) => Some(value),
            _ => None,
        }
    }

    pub fn is_push(&self) -> bool {
        matches!(self.kind, ValueKind::Push(_))
    }
}

/// One complete top-level RESP3 frame and its exact byte span.
#[derive(Debug, Clone, PartialEq)]
pub struct Message {
    pub value: Value,
    /// Absolute offset of the first byte of the frame (including attributes).
    pub start_offset: u64,
    /// Exclusive absolute offset immediately after the final CRLF.
    pub end_offset: u64,
}

impl Message {
    pub fn new(value: Value, start_offset: u64, end_offset: u64) -> Self {
        Self {
            value,
            start_offset,
            end_offset,
        }
    }

    pub fn is_push(&self) -> bool {
        self.value.is_push()
    }
}

impl fmt::Display for ValueKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ValueKind::SimpleString(_) => f.write_str("simple-string"),
            ValueKind::Error(_) => f.write_str("error"),
            ValueKind::Integer(value) => write!(f, "integer({value})"),
            ValueKind::Double(value) => write!(f, "double({value})"),
            ValueKind::Boolean(value) => write!(f, "boolean({value})"),
            ValueKind::BigNumber(_) => f.write_str("big-number"),
            ValueKind::BulkString(_) => f.write_str("bulk-string"),
            ValueKind::VerbatimString { .. } => f.write_str("verbatim-string"),
            ValueKind::Null => f.write_str("null"),
            ValueKind::Array(items) => write!(f, "array({})", items.len()),
            ValueKind::Map(entries) => write!(f, "map({})", entries.len()),
            ValueKind::Set(items) => write!(f, "set({})", items.len()),
            ValueKind::Push(items) => write!(f, "push({})", items.len()),
        }
    }
}
