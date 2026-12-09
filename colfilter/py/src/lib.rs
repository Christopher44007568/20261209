//! Python bindings for the colfilter columnar scan engine.

use std::path::PathBuf;

use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList, PyTuple};

use colfilter_core::format::{self, ColumnInput, DType};
use colfilter_core::scan::{self, Op, Threshold};

/// Build an exact scan threshold from a Python int or float.
fn threshold_of(obj: &Bound<'_, PyAny>) -> PyResult<Threshold> {
    if obj.is_instance_of::<pyo3::types::PyInt>() {
        let mut overflow: std::os::raw::c_int = 0;
        let v = unsafe { ffi::PyLong_AsLongLongAndOverflow(obj.as_ptr(), &mut overflow) };
        if overflow > 0 {
            return Ok(Threshold::BigPos);
        }
        if overflow < 0 {
            return Ok(Threshold::BigNeg);
        }
        if v == -1 && PyErr::occurred(obj.py()) {
            return Err(PyErr::fetch(obj.py()));
        }
        return Ok(Threshold::Int(v));
    }
    if let Ok(v) = obj.extract::<f64>() {
        return Ok(Threshold::Float(v));
    }
    Err(PyTypeError::new_err("threshold must be an int or float"))
}

/// RAII wrapper around a CPython buffer view (C-contiguous, with format).
struct RawBuffer {
    inner: ffi::Py_buffer,
}

impl RawBuffer {
    fn get_writable(obj: &Bound<'_, PyAny>) -> PyResult<Self> {
        let mut buf: ffi::Py_buffer = unsafe { std::mem::zeroed() };
        let flags = ffi::PyBUF_C_CONTIGUOUS | ffi::PyBUF_FORMAT | ffi::PyBUF_WRITABLE;
        let rc = unsafe { ffi::PyObject_GetBuffer(obj.as_ptr(), &mut buf, flags) };
        if rc != 0 {
            return Err(PyErr::fetch(obj.py()));
        }
        Ok(RawBuffer { inner: buf })
    }

    fn get(obj: &Bound<'_, PyAny>) -> PyResult<Self> {
        let mut buf: ffi::Py_buffer = unsafe { std::mem::zeroed() };
        let flags = ffi::PyBUF_C_CONTIGUOUS | ffi::PyBUF_FORMAT;
        let rc = unsafe { ffi::PyObject_GetBuffer(obj.as_ptr(), &mut buf, flags) };
        if rc != 0 {
            return Err(PyErr::fetch(obj.py()));
        }
        Ok(RawBuffer { inner: buf })
    }

    fn ndim(&self) -> i32 {
        self.inner.ndim
    }

    fn len_bytes(&self) -> usize {
        self.inner.len as usize
    }

    fn itemsize(&self) -> usize {
        self.inner.itemsize as usize
    }

    fn format_str(&self) -> String {
        if self.inner.format.is_null() {
            return "B".to_string();
        }
        unsafe { std::ffi::CStr::from_ptr(self.inner.format) }
            .to_string_lossy()
            .into_owned()
    }

    fn as_bytes(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.inner.buf as *const u8, self.len_bytes()) }
    }
}

impl Drop for RawBuffer {
    fn drop(&mut self) {
        unsafe { ffi::PyBuffer_Release(&mut self.inner) };
    }
}

/// Map a PEP 3118 format string + itemsize to a column dtype.
fn dtype_of(fmt: &str, itemsize: usize) -> PyResult<DType> {
    let code = fmt
        .trim_start_matches(['@', '=', '<', '>', '!'])
        .chars()
        .next()
        .unwrap_or('B');
    if fmt.starts_with('>') {
        return Err(PyTypeError::new_err(
            "big-endian buffers are not supported",
        ));
    }
    match (code, itemsize) {
        ('B', 1) => Ok(DType::U8),
        ('l' | 'q' | 'n', 8) => Ok(DType::I64),
        ('i' | 'l', 4) => Ok(DType::I32),
        ('d', 8) => Ok(DType::F64),
        _ => Err(PyTypeError::new_err(format!(
            "unsupported buffer format {fmt:?} (itemsize {itemsize}); \
             use int64/int32/uint8/float64 arrays"
        ))),
    }
}

/// Extract a column payload from a Python object: any C-contiguous buffer
/// (numpy array, array.array, ...) or a list of ints/floats.
fn column_from(obj: &Bound<'_, PyAny>) -> PyResult<(DType, Vec<u8>)> {
    if let Ok(buf) = RawBuffer::get(obj) {
        if buf.ndim() > 1 {
            return Err(PyTypeError::new_err("only 1-D arrays are supported"));
        }
        let dtype = dtype_of(&buf.format_str(), buf.itemsize())?;
        return Ok((dtype, buf.as_bytes().to_vec()));
    }
    // Fall back to Python sequences.
    if let Ok(ints) = obj.extract::<Vec<i64>>() {
        let mut bytes = Vec::with_capacity(ints.len() * 8);
        for v in ints {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        return Ok((DType::I64, bytes));
    }
    if let Ok(floats) = obj.extract::<Vec<f64>>() {
        let mut bytes = Vec::with_capacity(floats.len() * 8);
        for v in floats {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        return Ok((DType::F64, bytes));
    }
    Err(PyTypeError::new_err(
        "column data must be a buffer (numpy/array.array) or a list of numbers",
    ))
}

/// Pack a byte-per-row validity array (0 = null) into a bitmap.
fn validity_bitmap(obj: &Bound<'_, PyAny>) -> PyResult<(Vec<u8>, usize)> {
    let buf = RawBuffer::get(obj)
        .map_err(|_| PyTypeError::new_err("validity must be a buffer of bytes/bools"))?;
    let bytes = buf.as_bytes();
    let rows = bytes.len() / buf.itemsize().max(1);
    let mut bitmap = vec![0u8; rows.div_ceil(8)];
    match buf.itemsize() {
        1 => {
            for (i, &b) in bytes.iter().enumerate() {
                if b != 0 {
                    bitmap[i / 8] |= 1 << (i % 8);
                }
            }
        }
        8 => {
            for i in 0..rows {
                let v = u64::from_le_bytes(bytes[i * 8..i * 8 + 8].try_into().unwrap());
                if v != 0 {
                    bitmap[i / 8] |= 1 << (i % 8);
                }
            }
        }
        n => {
            return Err(PyTypeError::new_err(format!(
                "validity itemsize {n} not supported; use bool/uint8"
            )))
        }
    }
    Ok((bitmap, rows))
}

/// write_file(path, columns)
///
/// columns: iterable of (name, data) or (name, data, validity) tuples.
/// All columns must have the same row count (empty columns are allowed).
#[pyfunction]
fn write_file(path: &str, columns: &Bound<'_, PyAny>) -> PyResult<()> {
    let list: Bound<'_, PyList> = columns
        .extract()
        .map_err(|_| PyTypeError::new_err("columns must be a list of tuples"))?;

    let mut owned: Vec<(String, DType, Vec<u8>, Option<Vec<u8>>)> = Vec::new();
    // Row count is set by the first non-empty column; empty columns
    // (0 rows) are always allowed alongside it.
    let mut num_rows: Option<u64> = None;
    for item in list.iter() {
        let tup: Bound<'_, PyTuple> = item.extract().map_err(|_| {
            PyTypeError::new_err("each column must be (name, data[, validity])")
        })?;
        let name: String = tup.get_item(0)?.extract()?;
        let (dtype, data) = column_from(&tup.get_item(1)?)?;
        let rows = data.len() as u64 / dtype.size() as u64;
        match num_rows {
            None => num_rows = Some(rows),
            Some(0) => num_rows = Some(rows),
            Some(n) if n != rows && rows != 0 => {
                return Err(PyValueError::new_err(format!(
                    "column {name:?} has {rows} rows, expected {n} (or 0 for an empty column)"
                )))
            }
            _ => {}
        }
        let validity = if tup.len() >= 3 && !tup.get_item(2)?.is_none() {
            let (bitmap, vrows) = validity_bitmap(&tup.get_item(2)?)?;
            if vrows as u64 != rows {
                return Err(PyValueError::new_err(format!(
                    "validity for {name:?} has {vrows} rows, expected {rows}"
                )));
            }
            Some(bitmap)
        } else {
            None
        };
        owned.push((name, dtype, data, validity));
    }
    let num_rows = num_rows.unwrap_or(0);

    let inputs: Vec<ColumnInput> = owned
        .iter()
        .map(|(name, dtype, data, validity)| ColumnInput {
            name,
            dtype: *dtype,
            data,
            validity: validity.as_deref(),
        })
        .collect();
    format::write_file(&PathBuf::from(path), num_rows, &inputs)
        .map_err(|e| PyValueError::new_err(e.to_string()))
}

fn run_scan(
    py: Python<'_>,
    path: &str,
    column: &str,
    op: &str,
    threshold: Threshold,
    collect: bool,
) -> PyResult<scan::ScanOutcome> {
    let op = Op::parse(op).map_err(|e| PyValueError::new_err(e.to_string()))?;
    let path = PathBuf::from(path);
    let column = column.to_string();
    // Release the GIL: the scan is pure Rust and may run for seconds.
    py.detach(move || scan::scan_column(&path, &column, op, threshold, collect))
        .map_err(|e| PyValueError::new_err(e.to_string()))
}

/// scan_count(path, column, op, value) -> int
///
/// Count rows where `column op value` holds. Nulls never match.
#[pyfunction]
fn scan_count(
    py: Python<'_>,
    path: &str,
    column: &str,
    op: &str,
    value: &Bound<'_, PyAny>,
) -> PyResult<u64> {
    let threshold = threshold_of(value)?;
    Ok(run_scan(py, path, column, op, threshold, false)?.count)
}

/// scan_indices(path, column, op, value) -> bytes
///
/// Matching row indices as a little-endian u64 byte string. Wrap with
/// `numpy.frombuffer(result, dtype=numpy.uint64)` for a zero-copy view.
#[pyfunction]
fn scan_indices<'py>(
    py: Python<'py>,
    path: &str,
    column: &str,
    op: &str,
    value: &Bound<'_, PyAny>,
) -> PyResult<Bound<'py, PyBytes>> {
    let threshold = threshold_of(value)?;
    let out = run_scan(py, path, column, op, threshold, true)?;
    let indices = out.indices.unwrap_or_default();
    let bytes =
        unsafe { std::slice::from_raw_parts(indices.as_ptr() as *const u8, indices.len() * 8) };
    Ok(PyBytes::new(py, bytes))
}

/// scan_indices_into(path, column, op, value, out) -> int
///
/// Zero-copy variant: writes matching row indices as little-endian u64
/// into a writable 8-byte-item buffer (e.g. numpy uint64 array) and
/// returns the hit count. Raises ValueError if the buffer is too small.
#[pyfunction]
fn scan_indices_into(
    py: Python<'_>,
    path: &str,
    column: &str,
    op: &str,
    value: &Bound<'_, PyAny>,
    out: &Bound<'_, PyAny>,
) -> PyResult<u64> {
    let threshold = threshold_of(value)?;
    let op = Op::parse(op).map_err(|e| PyValueError::new_err(e.to_string()))?;
    let buf = RawBuffer::get_writable(out)
        .map_err(|_| PyTypeError::new_err("out must be a writable contiguous buffer"))?;
    if buf.itemsize() != 8 {
        return Err(PyTypeError::new_err(
            "out buffer must have 8-byte items (e.g. numpy uint64/int64)",
        ));
    }
    let capacity = buf.len_bytes() / 8;
    let slice = unsafe {
        std::slice::from_raw_parts_mut(buf.inner.buf as *mut u64, capacity)
    };
    let path_buf = PathBuf::from(path);
    let column_owned = column.to_string();
    let count = py
        .detach(move || {
            scan::scan_column_into(&path_buf, &column_owned, op, threshold, slice)
        })
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    if count as usize > capacity {
        return Err(PyValueError::new_err(format!(
            "out buffer too small: {count} hits, capacity {capacity}"
        )));
    }
    Ok(count)
}

/// info(path) -> dict with row count and column metadata.
#[pyfunction]
fn info(py: Python<'_>, path: &str) -> PyResult<Py<PyDict>> {
    let mut file = std::fs::File::open(path)
        .map_err(|e| PyValueError::new_err(format!("cannot open {path:?}: {e}")))?;
    let header =
        format::read_header(&mut file).map_err(|e| PyValueError::new_err(e.to_string()))?;
    let root = PyDict::new(py);
    root.set_item("rows", header.num_rows)?;
    let cols = PyList::empty(py);
    for c in &header.columns {
        let d = PyDict::new(py);
        d.set_item("name", &c.name)?;
        d.set_item(
            "dtype",
            match c.dtype {
                DType::I64 => "i64",
                DType::F64 => "f64",
                DType::I32 => "i32",
                DType::U8 => "u8",
            },
        )?;
        d.set_item("nullable", c.has_validity())?;
        cols.append(d)?;
    }
    root.set_item("columns", cols)?;
    Ok(root.unbind())
}

#[pymodule]
fn colfilter(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(write_file, m)?)?;
    m.add_function(wrap_pyfunction!(scan_count, m)?)?;
    m.add_function(wrap_pyfunction!(scan_indices, m)?)?;
    m.add_function(wrap_pyfunction!(scan_indices_into, m)?)?;
    m.add_function(wrap_pyfunction!(info, m)?)?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    Ok(())
}
