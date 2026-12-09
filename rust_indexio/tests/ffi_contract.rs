//! End-to-end tests driving the C ABI exactly like the Python ctypes wrapper.

use rust_indexio::core::scatter;
use rust_indexio::error::IndexError;
use rust_indexio::ffi::{
    indexio_gather_f64, indexio_gather_i64, indexio_scatter_f64, indexio_scatter_i64,
    indexio_scratch_bytes,
};

#[test]
fn ffi_gather_i64_with_negative_indices() {
    let source = [10i64, 20, 30, 40];
    let indices = [0i64, -1, 3, -4];
    let mut out = [0i64; 4];
    let status = unsafe {
        indexio_gather_i64(
            source.as_ptr(),
            source.len(),
            indices.as_ptr(),
            indices.len(),
            out.as_mut_ptr(),
        )
    };
    assert_eq!(status, IndexError::Ok as i32);
    assert_eq!(out, [10, 40, 40, 10]);
}

#[test]
fn ffi_gather_f64_basic() {
    let source = [1.5f64, 2.5, 3.5];
    let indices = [-1i64, 0];
    let mut out = [0.0f64; 2];
    let status = unsafe {
        indexio_gather_f64(
            source.as_ptr(),
            source.len(),
            indices.as_ptr(),
            indices.len(),
            out.as_mut_ptr(),
        )
    };
    assert_eq!(status, IndexError::Ok as i32);
    assert_eq!(out, [3.5, 1.5]);
}

#[test]
fn ffi_scatter_f64_last_write_wins() {
    let mut target = [0.0f64; 3];
    let indices = [2i64, 2, -1];
    let values = [1.0f64, 2.0, 3.0];
    let status = unsafe {
        indexio_scatter_f64(
            target.as_mut_ptr(),
            target.len(),
            indices.as_ptr(),
            values.as_ptr(),
            indices.len(),
        )
    };
    assert_eq!(status, IndexError::Ok as i32);
    assert_eq!(target, [0.0, 0.0, 3.0]);
}

#[test]
fn ffi_oob_is_atomic() {
    let mut target = [7i64, 8, 9];
    let snapshot = target;
    let indices = [0i64, 4, -4];
    let values = [1i64, 2, 3];
    let status = unsafe {
        indexio_scatter_i64(
            target.as_mut_ptr(),
            target.len(),
            indices.as_ptr(),
            values.as_ptr(),
            indices.len(),
        )
    };
    assert_eq!(status, IndexError::IndexOutOfBounds as i32);
    assert_eq!(target, snapshot);
}

#[test]
fn ffi_null_pointers_are_rejected() {
    let source = [1i64];
    let indices = [0i64];
    let mut out = [0i64];
    let status = unsafe {
        indexio_gather_i64(
            core::ptr::null(),
            source.len(),
            indices.as_ptr(),
            1,
            out.as_mut_ptr(),
        )
    };
    assert_eq!(status, IndexError::NullPointer as i32);
}

#[test]
fn ffi_empty_batches_are_valid() {
    let target = [1i64, 2];
    let mut out: [i64; 0] = [];
    let status = unsafe {
        indexio_gather_i64(
            target.as_ptr(),
            target.len(),
            [].as_ptr(),
            0,
            out.as_mut_ptr(),
        )
    };
    assert_eq!(status, IndexError::Ok as i32);
    assert_eq!(indexio_scratch_bytes(1_000_000), 0);
}

#[test]
fn core_reports_length_mismatch() {
    // The C ABI receives a single batch length; the wrapper validates
    // parity beforehand, and the generic core still guards against it.
    let mut target = [1i64, 2];
    let indices = [0i64, 1];
    let values = [9i64];
    assert_eq!(
        scatter(&mut target, &indices, &values),
        Err(IndexError::LengthMismatch)
    );
}
