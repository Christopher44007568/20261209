//! Incremental RESP3 stream parser.
//!
//! The parser is a push-style state machine. It never returns a partially
//! assembled message: [`Parser::feed`] emits only complete top-level frames.
//! Malformed frames produce [`Event::Error`] with an absolute stream offset
//! and the parser resynchronizes before continuing with later bytes.

mod connection;
mod error;
mod parser;
mod value;

pub use connection::Connection;
pub use error::{ErrorKind, ParseError};
pub use parser::{Event, Options, Parser, PushReport};
pub use value::{Attribute, Message, Value, ValueKind};

/// Parse one complete byte slice strictly and return all complete messages.
///
/// Unlike [`Parser::feed`], this convenience function stops at the first
/// malformed frame and returns its accurately located error.
pub fn parse_all(bytes: &[u8]) -> Result<Vec<Message>, ParseError> {
    let mut parser = Parser::new();
    let report = parser.feed(bytes);
    let mut messages = Vec::new();
    for event in report.events {
        match event {
            Event::Message(message) => messages.push(message),
            Event::Error(error) => return Err(error),
        }
    }
    parser.finish()?;
    Ok(messages)
}
