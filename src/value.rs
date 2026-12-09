//! Owned DOM representation and an event-driven builder.
//!
//! [`ValueBuilder`] consumes [`Event`]s and yields a complete [`Value`] once
//! per top-level item. It is layered on top of the streaming decoder; the
//! fast path (events only) never allocates.
use crate::event::Event;

/// An owned CBOR value.
#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    Uint(u64),
    Nint(u64),
    Bytes(Vec<u8>),
    Text(String),
    Array(Vec<Value>),
    Map(Vec<(Value, Value)>),
    Tag(u64, Box<Value>),
    Simple(u8),
    Bool(bool),
    Null,
    Undefined,
    Float(f64),
}

enum Frame {
    Array(Vec<Value>),
    /// Completed values; keys and values alternate.
    Map(Vec<Value>),
    Bytes(Vec<u8>),
    Text(String),
    Tag(u64),
}

/// Builds owned [`Value`]s from a stream of events.
#[derive(Default)]
pub struct ValueBuilder {
    stack: Vec<Frame>,
}

impl ValueBuilder {
    pub fn new() -> Self {
        Self::default()
    }

    /// Push one event. Returns `Some(value)` each time a top-level item
    /// completes, `None` while a container is still open.
    pub fn push(&mut self, event: &Event<'_>) -> Option<Value> {
        let completed: Option<Value> = match event {
            Event::Uint(n) => Some(Value::Uint(*n)),
            Event::Nint(n) => Some(Value::Nint(*n)),
            Event::Bytes(b) => Some(Value::Bytes(b.to_vec())),
            Event::Text(t) => Some(Value::Text((*t).to_owned())),
            Event::Bool(b) => Some(Value::Bool(*b)),
            Event::Null => Some(Value::Null),
            Event::Undefined => Some(Value::Undefined),
            Event::Simple(v) => Some(Value::Simple(*v)),
            Event::Float16(f) => Some(Value::Float(*f as f64)),
            Event::Float32(f) => Some(Value::Float(*f as f64)),
            Event::Float64(f) => Some(Value::Float(*f)),
            Event::ArrayStart(_) | Event::ArrayStartIndef => {
                self.stack.push(Frame::Array(Vec::new()));
                None
            }
            Event::MapStart(_) | Event::MapStartIndef => {
                self.stack.push(Frame::Map(Vec::new()));
                None
            }
            Event::BytesStartIndef => {
                self.stack.push(Frame::Bytes(Vec::new()));
                None
            }
            Event::TextStartIndef => {
                self.stack.push(Frame::Text(String::new()));
                None
            }
            Event::BytesChunk(c) => {
                if let Some(Frame::Bytes(acc)) = self.stack.last_mut() {
                    acc.extend_from_slice(c);
                }
                None
            }
            Event::TextChunk(c) => {
                if let Some(Frame::Text(acc)) = self.stack.last_mut() {
                    acc.push_str(c);
                }
                None
            }
            Event::Tag(n) => {
                self.stack.push(Frame::Tag(*n));
                None
            }
            Event::ContainerEnd => match self.stack.pop() {
                Some(Frame::Array(items)) => Some(Value::Array(items)),
                Some(Frame::Map(items)) => Some(Value::Map(into_pairs(items))),
                Some(Frame::Bytes(acc)) => Some(Value::Bytes(acc)),
                Some(Frame::Text(acc)) => Some(Value::Text(acc)),
                Some(Frame::Tag(_)) | None => None,
            },
        };
        match completed {
            Some(v) => self.attach(v),
            None => None,
        }
    }

    fn attach(&mut self, v: Value) -> Option<Value> {
        match self.stack.last_mut() {
            Some(Frame::Array(items)) | Some(Frame::Map(items)) => {
                items.push(v);
                None
            }
            Some(Frame::Tag(n)) => {
                let n = *n;
                self.stack.pop();
                self.attach(Value::Tag(n, Box::new(v)))
            }
            // Bytes/Text frames only receive chunks; a stray value there is
            // a decoder-level impossibility, so drop it defensively.
            Some(Frame::Bytes(_)) | Some(Frame::Text(_)) => None,
            None => Some(v),
        }
    }
}

fn into_pairs(items: Vec<Value>) -> Vec<(Value, Value)> {
    let mut pairs = Vec::with_capacity(items.len() / 2);
    let mut it = items.into_iter();
    while let (Some(k), Some(v)) = (it.next(), it.next()) {
        pairs.push((k, v));
    }
    pairs
}
