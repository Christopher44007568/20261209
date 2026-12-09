use std::collections::VecDeque;
use std::io::{self, Read};

use crate::error::ParseError;
use crate::parser::{Event, Options, Parser};
use crate::value::Message;

/// A blocking single-connection reader built on top of [`Parser`].
///
/// The read buffer is fixed-size (8 KiB by default), so transport chunk sizes
/// do not determine parser memory use. Errors are returned as stream events;
/// after a malformed frame the parser resynchronizes and this reader can keep
/// returning later legal messages.
#[derive(Debug)]
pub struct Connection<R> {
    reader: R,
    parser: Parser,
    read_buffer: Vec<u8>,
    pending: VecDeque<Event>,
    terminal_error: Option<ParseError>,
    eof_reached: bool,
}

impl<R: Read> Connection<R> {
    pub fn new(reader: R) -> Self {
        Self::with_options(reader, Options::default(), 8 * 1024)
    }

    pub fn with_options(reader: R, options: Options, read_buffer_size: usize) -> Self {
        let read_buffer_size = read_buffer_size.max(1);
        Self {
            reader,
            parser: Parser::with_options(options),
            read_buffer: vec![0u8; read_buffer_size],
            pending: VecDeque::new(),
            terminal_error: None,
            eof_reached: false,
        }
    }

    pub fn parser(&self) -> &Parser {
        &self.parser
    }

    pub fn parser_mut(&mut self) -> &mut Parser {
        &mut self.parser
    }

    pub fn into_inner(self) -> R {
        self.reader
    }

    /// Return the next ordered parser event, or `Ok(None)` at clean EOF.
    pub fn next_event(&mut self) -> io::Result<Option<Event>> {
        loop {
            if let Some(event) = self.pending.pop_front() {
                return Ok(Some(event));
            }
            if self.eof_reached {
                if let Some(error) = self.terminal_error.take() {
                    return Ok(Some(Event::Error(error)));
                }
                return Ok(None);
            }

            let read_count = self.reader.read(&mut self.read_buffer)?;
            if read_count == 0 {
                self.eof_reached = true;
                if let Err(error) = self.parser.finish() {
                    self.terminal_error = Some(error);
                }
                continue;
            }

            let report = self.parser.feed(&self.read_buffer[..read_count]);
            self.pending.extend(report.events);
        }
    }

    /// Return the next complete message. A malformed frame is represented as
    /// `Ok(Err(_))`; call again to continue recovery on the same connection.
    pub fn next_result(&mut self) -> io::Result<Option<Result<Message, ParseError>>> {
        match self.next_event()? {
            Some(Event::Message(message)) => Ok(Some(Ok(message))),
            Some(Event::Error(error)) => Ok(Some(Err(error))),
            None => Ok(None),
        }
    }

    /// Convenience iterator-style helper for callers that only want messages
    /// and intend to inspect errors through [`Connection::next_result`].
    pub fn next_message(&mut self) -> io::Result<Option<Message>> {
        loop {
            match self.next_result()? {
                Some(Ok(message)) => return Ok(Some(message)),
                Some(Err(_)) => continue,
                None => return Ok(None),
            }
        }
    }
}
