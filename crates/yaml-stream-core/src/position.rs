use std::fmt;

use saphyr::Marker;

/// A one-based source location. `index` remains zero-based and counts
/// Unicode scalar values, matching the underlying YAML parser.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct SourceLocation {
    pub line: usize,
    pub column: usize,
    pub index: usize,
}

impl SourceLocation {
    #[must_use]
    pub const fn new(line: usize, column: usize, index: usize) -> Self {
        Self {
            line,
            column,
            index,
        }
    }

    #[must_use]
    pub(crate) fn from_marker(marker: Marker) -> Self {
        Self {
            line: marker.line(),
            column: marker.col() + 1,
            index: marker.index(),
        }
    }

    #[must_use]
    pub(crate) fn offset(self, base: Self) -> Self {
        Self {
            line: base.line.saturating_add(self.line.saturating_sub(1)),
            column: self.column,
            index: base.index.saturating_add(self.index),
        }
    }
}

impl fmt::Display for SourceLocation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}:{}", self.line, self.column)
    }
}

/// An absolute half-open byte/character range in the source stream.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct SourceSpan {
    pub start: SourceLocation,
    pub end: SourceLocation,
}

impl SourceSpan {
    #[must_use]
    pub const fn new(start: SourceLocation, end: SourceLocation) -> Self {
        Self { start, end }
    }
}
