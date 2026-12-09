"""Python wrapper for the Rust CSR SpMV kernel (ctypes, no third-party deps).

The Rust component owns exactly one canonical CSR copy of the matrix:
duplicates are summed, empty rows are preserved, and IEEE-754 extreme
values propagate deterministically. Works with the built-in `array`
module; numpy arrays are accepted transparently when numpy is present.
"""

import ctypes
import os
from array import array

_HERE = os.path.dirname(os.path.abspath(__file__))
_DEFAULT_LIB = os.path.join(_HERE, "..", "rust", "target", "release", "libspmv.so")

SPMV_OK = 0
SPMV_ERR_NULL = 1
SPMV_ERR_SHAPE = 2
SPMV_ERR_INDEX = 3
SPMV_ERR_ALLOC = 4

_ERRORS = {
    SPMV_ERR_NULL: "null pointer passed to spmv",
    SPMV_ERR_SHAPE: "inconsistent shape or malformed CSR structure",
    SPMV_ERR_INDEX: "row/column index out of bounds",
    SPMV_ERR_ALLOC: "allocation failed",
}


class SpmvError(Exception):
    """Raised when the Rust kernel rejects its inputs."""


def _check(code):
    if code != SPMV_OK:
        raise SpmvError(_ERRORS.get(code, "unknown error %d" % code))


def _load_library():
    path = os.environ.get("SPMV_LIB", _DEFAULT_LIB)
    lib = ctypes.CDLL(path)
    ptr = ctypes.c_void_p
    u64 = ctypes.c_uint64
    out = ctypes.POINTER(u64)
    lib.spmv_from_coo.restype = ctypes.c_int
    lib.spmv_from_coo.argtypes = [u64, u64, u64, ptr, ptr, ptr,
                                  ctypes.POINTER(ptr)]
    lib.spmv_from_csr.restype = ctypes.c_int
    lib.spmv_from_csr.argtypes = [u64, u64, ptr, ptr, ptr, u64,
                                  ctypes.POINTER(ptr)]
    lib.spmv_matvec.restype = ctypes.c_int
    lib.spmv_matvec.argtypes = [ptr, ptr, u64, ptr, u64]
    lib.spmv_shape.restype = ctypes.c_int
    lib.spmv_shape.argtypes = [ptr, out, out, out]
    lib.spmv_nbytes.restype = u64
    lib.spmv_nbytes.argtypes = [ptr]
    lib.spmv_free.restype = None
    lib.spmv_free.argtypes = [ptr]
    return lib


_LIB = _load_library()


def _is_numpy(obj):
    return type(obj).__module__.split(".")[0] == "numpy"


def _as_u64_buffer(seq):
    """Return (address, length, keepalive) for a uint64 view of `seq`."""
    if _is_numpy(seq):
        arr = seq
        if arr.dtype != "uint64":
            arr = arr.astype("uint64", copy=False)
        if not arr.flags["C_CONTIGUOUS"]:
            arr = arr.copy()
        return arr.ctypes.data, arr.size, arr
    if isinstance(seq, array) and seq.typecode == "Q" and seq.itemsize == 8:
        return seq.buffer_info()[0], len(seq), seq
    buf = array("Q", seq)
    return buf.buffer_info()[0], len(buf), buf


def _as_u32_buffer(seq):
    """Return (address, length, keepalive) for a uint32 view of `seq`."""
    if _is_numpy(seq):
        arr = seq
        if arr.dtype != "uint32":
            arr = arr.astype("uint32", copy=False)
        if not arr.flags["C_CONTIGUOUS"]:
            arr = arr.copy()
        return arr.ctypes.data, arr.size, arr
    if isinstance(seq, array) and seq.typecode == "I" and seq.itemsize == 4:
        return seq.buffer_info()[0], len(seq), seq
    buf = array("I", seq)
    return buf.buffer_info()[0], len(buf), buf


def _as_f64_buffer(seq):
    """Return (address, length, keepalive) for a float64 view of `seq`."""
    if _is_numpy(seq):
        arr = seq
        if arr.dtype != "float64":
            arr = arr.astype("float64", copy=False)
        if not arr.flags["C_CONTIGUOUS"]:
            arr = arr.copy()
        return arr.ctypes.data, arr.size, arr
    if isinstance(seq, array) and seq.typecode == "d":
        return seq.buffer_info()[0], len(seq), seq
    buf = array("d", seq)
    return buf.buffer_info()[0], len(buf), buf


class SpmvMatrix:
    """Opaque handle to a canonical CSR matrix living in the Rust component."""

    def __init__(self, handle, nrows, ncols):
        if not handle:
            raise SpmvError("null matrix handle")
        self._handle = handle
        self._nrows = nrows
        self._ncols = ncols

    @classmethod
    def from_coo(cls, rows, cols, vals, shape):
        """Build from COO triplets; duplicate (row, col) entries are summed."""
        nrows, ncols = int(shape[0]), int(shape[1])
        r_ptr, r_len, r_keep = _as_u64_buffer(rows)
        c_ptr, c_len, c_keep = _as_u64_buffer(cols)
        v_ptr, v_len, v_keep = _as_f64_buffer(vals)
        if not (r_len == c_len == v_len):
            raise SpmvError("rows/cols/vals length mismatch")
        out = ctypes.c_void_p()
        _check(_LIB.spmv_from_coo(nrows, ncols, r_len,
                                  r_ptr, c_ptr, v_ptr, ctypes.byref(out)))
        # Buffers are copied during construction; keep them alive until done.
        del r_keep, c_keep, v_keep
        return cls(out.value, nrows, ncols)

    @classmethod
    def from_csr(cls, indptr, indices, data, shape):
        """Build from CSR arrays (single exact copy, no canonicalization)."""
        nrows, ncols = int(shape[0]), int(shape[1])
        p_ptr, p_len, p_keep = _as_u64_buffer(indptr)
        i_ptr, i_len, i_keep = _as_u32_buffer(indices)
        d_ptr, d_len, d_keep = _as_f64_buffer(data)
        if p_len != nrows + 1:
            raise SpmvError("indptr must have nrows + 1 entries")
        if i_len != d_len:
            raise SpmvError("indices/data length mismatch")
        out = ctypes.c_void_p()
        _check(_LIB.spmv_from_csr(nrows, ncols, p_ptr, i_ptr, d_ptr, i_len,
                                  ctypes.byref(out)))
        del p_keep, i_keep, d_keep
        return cls(out.value, nrows, ncols)

    @property
    def shape(self):
        return (self._nrows, self._ncols)

    @property
    def nnz(self):
        nnz = ctypes.c_uint64()
        _check(_LIB.spmv_shape(self._handle, None, None, ctypes.byref(nnz)))
        return nnz.value

    @property
    def nbytes(self):
        """Exact bytes of matrix storage held by the Rust component."""
        return _LIB.spmv_nbytes(self._handle)

    def matvec(self, x):
        """Return y = A @ x as a fresh float64 vector."""
        x_ptr, x_len, x_keep = _as_f64_buffer(x)
        if x_len != self._ncols:
            raise SpmvError(
                "x has length %d, expected %d" % (x_len, self._ncols))
        if _is_numpy(x):
            import numpy as np
            y = np.empty(self._nrows, dtype="float64")
            y_ptr = y.ctypes.data
        else:
            y = array("d", bytes(8 * self._nrows))
            y_ptr = y.buffer_info()[0]
        _check(_LIB.spmv_matvec(self._handle, x_ptr, x_len, y_ptr,
                                self._nrows))
        del x_keep
        return y

    def close(self):
        if self._handle:
            _LIB.spmv_free(self._handle)
            self._handle = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False

    def __del__(self):
        self.close()
