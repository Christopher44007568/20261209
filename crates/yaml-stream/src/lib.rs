//! Stable, bounded multi-document YAML stream parsing.
//!
//! ```
//! use yaml_stream::parse_str;
//!
//! let documents = parse_str("name: first\n---\nname: second\n").unwrap();
//! assert_eq!(documents.len(), 2);
//! assert_eq!(
//!     documents[1].root.as_mapping_get("name").unwrap().as_str(),
//!     Some("second")
//! );
//! ```

use std::{fmt, io::Read};

pub use yaml_stream_core::{
    parse_str, parse_str_with_stats, split_document_chunks, Document, DocumentChunk, Node,
    ParseStats, SourceLocation, SourceSpan, StreamError, MAX_ACTIVE_DOCUMENTS,
};

/// Read and parse a UTF-8 YAML stream into an ordered document list.
///
/// # Errors
/// Returns an I/O or YAML parsing error.
pub fn parse_reader<R: Read>(mut reader: R) -> Result<Vec<Document>, Error> {
    let mut source = String::new();
    reader.read_to_string(&mut source).map_err(Error::Io)?;
    parse_str(&source).map_err(Error::Yaml)
}

/// An owned iterator over parsed documents.
pub struct DocumentStream {
    documents: std::vec::IntoIter<Document>,
    parsed: usize,
}

impl DocumentStream {
    /// Parse a borrowed source stream.
    ///
    /// # Errors
    /// Returns the first YAML error in stream order.
    pub fn parse(source: &str) -> Result<Self, StreamError> {
        Ok(Self::from_documents(parse_str(source)?))
    }

    /// Read and parse a UTF-8 YAML stream.
    ///
    /// # Errors
    /// Returns an I/O or YAML parsing error.
    pub fn from_reader<R: Read>(mut reader: R) -> Result<Self, Error> {
        let mut source = String::new();
        reader.read_to_string(&mut source).map_err(Error::Io)?;
        Self::parse(&source).map_err(Error::Yaml)
    }

    #[must_use]
    pub fn from_documents(documents: Vec<Document>) -> Self {
        Self {
            documents: documents.into_iter(),
            parsed: 0,
        }
    }

    /// Number of documents returned so far.
    #[must_use]
    pub const fn parsed(&self) -> usize {
        self.parsed
    }
}

impl Iterator for DocumentStream {
    type Item = Document;

    fn next(&mut self) -> Option<Self::Item> {
        let document = self.documents.next()?;
        self.parsed += 1;
        Some(document)
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        self.documents.size_hint()
    }
}

impl ExactSizeIterator for DocumentStream {}

/// Read error for [`DocumentStream::from_reader`].
#[derive(Debug)]
pub enum Error {
    Io(std::io::Error),
    Yaml(StreamError),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(error) => write!(f, "I/O error: {error}"),
            Self::Yaml(error) => error.fmt(f),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(error) => Some(error),
            Self::Yaml(error) => Some(error),
        }
    }
}
