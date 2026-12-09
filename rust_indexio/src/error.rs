//! Status codes shared across the C ABI.
//!
//! Every FFI entry point returns `0` on success and one of these
//! non-zero codes otherwise. The codes are part of the stable interface
//! consumed by the Python `ctypes` wrapper.

#[repr(i32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IndexError {
    Ok = 0,
    NullPointer = 1,
    /// An index falls outside `[-n, n - 1]` for the target array of length `n`.
    IndexOutOfBounds = 2,
    /// `values.len() != indices.len()` on a scatter call.
    LengthMismatch = 3,
}

impl IndexError {
    pub fn message(self) -> &'static str {
        match self {
            IndexError::Ok => "ok",
            IndexError::NullPointer => "null pointer passed to an indexio entry point",
            IndexError::IndexOutOfBounds => "index out of bounds (the whole batch was rejected)",
            IndexError::LengthMismatch => "values and indices must have the same length",
        }
    }
}

impl core::fmt::Display for IndexError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(self.message())
    }
}

impl core::error::Error for IndexError {}
