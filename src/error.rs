use std::fmt;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SummaryError {
    InvalidDimension(String),
    InvalidLength(String),
    InvalidEncoding(String),
    UnknownObject(u32),
}

impl fmt::Display for SummaryError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SummaryError::InvalidDimension(message) => write!(f, "invalid dimension: {message}"),
            SummaryError::InvalidLength(message) => write!(f, "invalid vector length: {message}"),
            SummaryError::InvalidEncoding(message) => {
                write!(f, "invalid summary encoding: {message}")
            }
            SummaryError::UnknownObject(id) => write!(f, "unknown object id {id}"),
        }
    }
}

impl std::error::Error for SummaryError {}

pub type Result<T> = std::result::Result<T, SummaryError>;
