//! C ABI entry points used by the Python `ctypes` wrapper.
//!
//! Two element types are exported: signed 64-bit integers (`i64`) and
//! IEEE-754 double precision floats (`f64`). All lengths are explicit
//! `usize` arguments so the wrapper never relies on NUL termination.

use crate::core::{gather, scatter, scratch_bytes};
use crate::error::IndexError;

/// Build a slice from a raw pointer/length pair, rejecting null pointers
/// even when the length is zero.
#[inline]
unsafe fn as_slice<'a, T>(ptr: *const T, len: usize) -> Result<&'a [T], IndexError> {
    if ptr.is_null() {
        Err(IndexError::NullPointer)
    } else {
        Ok(unsafe { core::slice::from_raw_parts(ptr, len) })
    }
}

#[inline]
unsafe fn as_mut_slice<'a, T>(ptr: *mut T, len: usize) -> Result<&'a mut [T], IndexError> {
    if ptr.is_null() {
        Err(IndexError::NullPointer)
    } else {
        Ok(unsafe { core::slice::from_raw_parts_mut(ptr, len) })
    }
}

#[inline]
fn code(result: Result<(), IndexError>) -> i32 {
    match result {
        Ok(()) => IndexError::Ok as i32,
        Err(error) => error as i32,
    }
}

/// C ABI: i64 gather. See `indexio_gather_f64` for semantics.
///
/// # Safety
/// `source` must point to `source_len` readable i64 values, `indices` to
/// `batch` readable i64 values and `out` to `batch` writable i64 values.
#[no_mangle]
pub unsafe extern "C" fn indexio_gather_i64(
    source: *const i64,
    source_len: usize,
    indices: *const i64,
    batch: usize,
    out: *mut i64,
) -> i32 {
    let result = (|| {
        let source = unsafe { as_slice(source, source_len) }?;
        let indices = unsafe { as_slice(indices, batch) }?;
        let out = unsafe { as_mut_slice(out, batch) }?;
        gather(source, indices, out)
    })();
    code(result)
}

/// C ABI: f64 gather.
///
/// Reads `batch` positions named by `indices` (negative indices count from
/// the end) out of `source` and writes them into `out`. Returns a non-zero
/// status if any index is out of bounds; in that case `out` is untouched.
///
/// # Safety
/// Same pointer contract as `indexio_gather_i64`, with f64 element type.
#[no_mangle]
pub unsafe extern "C" fn indexio_gather_f64(
    source: *const f64,
    source_len: usize,
    indices: *const i64,
    batch: usize,
    out: *mut f64,
) -> i32 {
    let result = (|| {
        let source = unsafe { as_slice(source, source_len) }?;
        let indices = unsafe { as_slice(indices, batch) }?;
        let out = unsafe { as_mut_slice(out, batch) }?;
        gather(source, indices, out)
    })();
    code(result)
}

/// C ABI: i64 scatter with stable duplicate merging.
///
/// # Safety
/// `target` must point to `target_len` writable i64 values; `indices` and
/// `values` must each point to `batch` readable i64 values.
#[no_mangle]
pub unsafe extern "C" fn indexio_scatter_i64(
    target: *mut i64,
    target_len: usize,
    indices: *const i64,
    values: *const i64,
    batch: usize,
) -> i32 {
    let result = (|| {
        let target = unsafe { as_mut_slice(target, target_len) }?;
        let indices = unsafe { as_slice(indices, batch) }?;
        let values = unsafe { as_slice(values, batch) }?;
        scatter(target, indices, values)
    })();
    code(result)
}

/// C ABI: f64 scatter with stable duplicate merging.
///
/// # Safety
/// Same pointer contract as `indexio_scatter_i64`, with f64 target/values.
#[no_mangle]
pub unsafe extern "C" fn indexio_scatter_f64(
    target: *mut f64,
    target_len: usize,
    indices: *const i64,
    values: *const f64,
    batch: usize,
) -> i32 {
    let result = (|| {
        let target = unsafe { as_mut_slice(target, target_len) }?;
        let indices = unsafe { as_slice(indices, batch) }?;
        let values = unsafe { as_slice(values, batch) }?;
        scatter(target, indices, values)
    })();
    code(result)
}

/// C ABI: auxiliary bytes (beyond the caller's output array) required by a
/// batch of `batch` operations. Always zero for the current engine.
#[no_mangle]
pub extern "C" fn indexio_scratch_bytes(batch: usize) -> u64 {
    scratch_bytes(batch) as u64
}

/// C ABI: human-readable message for a status code.
///
/// # Safety
/// The returned pointer refers to a static string and is always valid.
#[no_mangle]
pub extern "C" fn indexio_status_message(status: i32) -> *const core::ffi::c_char {
    static MESSAGES: [&core::ffi::CStr; 4] = [
        c"ok",
        c"null pointer passed to an indexio entry point",
        c"index out of bounds (the whole batch was rejected)",
        c"values and indices must have the same length",
    ];
    let unknown = c"unknown indexio status code";
    let message = MESSAGES
        .get(usize::try_from(status).unwrap_or(usize::MAX))
        .copied()
        .unwrap_or(unknown);
    message.as_ptr()
}
