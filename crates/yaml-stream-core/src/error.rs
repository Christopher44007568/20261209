use std::{fmt, time::Duration};

use saphyr::ScanError;

use crate::SourceLocation;

/// A stable error from either the YAML scanner or the object builder.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StreamError {
    document: usize,
    location: SourceLocation,
    message: String,
}

impl StreamError {
    #[must_use]
    pub fn new(document: usize, location: SourceLocation, message: impl Into<String>) -> Self {
        Self {
            document,
            location,
            message: message.into(),
        }
    }

    #[must_use]
    pub(crate) fn from_scan(document: usize, base: SourceLocation, error: &ScanError) -> Self {
        let location = SourceLocation::from_marker(*error.marker()).offset(base);
        Self::new(document, location, error.info())
    }

    #[must_use]
    pub const fn document(&self) -> usize {
        self.document
    }

    #[must_use]
    pub const fn location(&self) -> SourceLocation {
        self.location
    }

    #[must_use]
    pub fn message(&self) -> &str {
        &self.message
    }
}

impl fmt::Display for StreamError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "document {} at {}: {}",
            self.document, self.location, self.message
        )
    }
}

impl std::error::Error for StreamError {}

/// Parsing measurements. `max_active_documents` never exceeds
/// [`MAX_ACTIVE_DOCUMENTS`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ParseStats {
    pub documents: usize,
    pub input_bytes: usize,
    pub workers: usize,
    pub max_active_documents: usize,
    pub elapsed: Duration,
}

impl ParseStats {
    #[must_use]
    pub fn megabytes_per_second(&self) -> f64 {
        let seconds = self.elapsed.as_secs_f64();
        if seconds == 0.0 {
            return 0.0;
        }
        self.input_bytes as f64 / seconds / 1_000_000.0
    }
}
