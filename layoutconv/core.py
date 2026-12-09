"""High-level Python API for C++ 4D tensor layout conversion.

Two common 4D image/tensor memory layouts are supported:

* ``NCHW`` -- axes ``(N, C, H, W)`` (PyTorch, cuDNN, many CV stacks).
* ``NHWC`` -- axes ``(N, H, W, C)`` (TensorFlow, TFLite, OpenCV DNN).

The conversion is implemented in the bundled C++17 library and is exact for
every numeric dtype whose element size is 1/2/4/8 bytes (and a byte-copy
fallback for wider dtypes). Arbitrary NumPy strides are honoured, so
non-contiguous slices and dimensions of length one are handled correctly.
The input array is never modified; the result is a new C-contiguous array in
the destination layout.
"""
from __future__ import annotations

import ctypes
from typing import Any, Sequence

from ._native import load_library

NCHW = "NCHW"
NHWC = "NHWC"
LAYOUTS = (NCHW, NHWC)

# perm[k] = source axis feeding destination axis k (same convention as
# numpy.transpose(axes)).
_PERMUTATIONS = {
    (NCHW, NHWC): (0, 2, 3, 1),
    (NHWC, NCHW): (0, 3, 1, 2),
    (NCHW, NCHW): (0, 1, 2, 3),
    (NHWC, NHWC): (0, 1, 2, 3),
}


class LayoutConvError(RuntimeError):
    """Raised when the native conversion rejects a request."""


# The native runtime defaults to every visible core. On heterogeneous or
# shared hosts a moderate cap gives the best median latency and the smallest
# call-to-call variance for 4D layout transposes; callers can override with
# ``threads=`` (``0`` restores the native all-core default).
DEFAULT_THREAD_CAP = 8
_resolved_default_threads: int | None = None


def _resolve_threads(threads: int | None) -> int:
    global _resolved_default_threads
    if threads is not None:
        return int(threads)
    if _resolved_default_threads is None:
        try:
            native_max = int(load_library().layoutconv_default_threads())
        except Exception:  # pragma: no cover - binding should always load
            native_max = 1
        _resolved_default_threads = max(1, min(DEFAULT_THREAD_CAP, native_max))
    return _resolved_default_threads


class Layout:
    """Layout tag constants. Strings are accepted everywhere as well."""

    NCHW = NCHW
    NHWC = NHWC


def _normalize_layout(layout: str) -> str:
    if not isinstance(layout, str):
        raise TypeError(
            f"layout must be 'NCHW' or 'NHWC', got {type(layout).__name__}"
        )
    normalized = layout.strip().upper().replace("-", "").replace("_", "")
    if normalized not in LAYOUTS:
        raise ValueError(
            f"unknown layout {layout!r}; expected one of {LAYOUTS}"
        )
    return normalized


def _numpy():
    try:
        import numpy as np
    except ImportError as exc:  # pragma: no cover - environment guard
        raise LayoutConvError(
            "layoutconv high-level API requires NumPy; install it with "
            "`pip install numpy` or use the ctypes C ABI directly"
        ) from exc
    return np


def _call_permute(src_ptr: int, dst_ptr: int, src_shape: Sequence[int],
                  dst_shape: Sequence[int], src_strides_elements: Sequence[int],
                  dst_strides_elements: Sequence[int], perm: Sequence[int],
                  itemsize: int, threads: int) -> None:
    lib = load_library()
    shape_src = (ctypes.c_int64 * 4)(*[int(v) for v in src_shape])
    shape_dst = (ctypes.c_int64 * 4)(*[int(v) for v in dst_shape])
    strides_src = (ctypes.c_int64 * 4)(*[int(v) for v in src_strides_elements])
    strides_dst = (ctypes.c_int64 * 4)(*[int(v) for v in dst_strides_elements])
    perm_array = (ctypes.c_int * 4)(*[int(v) for v in perm])
    error_buffer = ctypes.create_string_buffer(512)

    rc = lib.layoutconv_permute4(
        ctypes.c_void_p(src_ptr),
        ctypes.c_void_p(dst_ptr),
        shape_src,
        shape_dst,
        strides_src,
        strides_dst,
        perm_array,
        ctypes.c_int(int(itemsize)),
        ctypes.c_int(int(threads)),
        error_buffer,
        ctypes.c_int(512),
    )
    if rc != 0:
        message = error_buffer.value.decode("utf-8", errors="replace") or (
            f"native conversion failed with status {rc}"
        )
        raise LayoutConvError(message)


def permute(x: Any, axes: Sequence[int], *,
             threads: int | None = None) -> Any:
    """Generic 4-axis permutation with the same axis convention as
    ``numpy.transpose``: ``out.shape[k] == x.shape[axes[k]]``.

    Honours arbitrary strides of ``x`` and returns a C-contiguous array.
    """
    np = _numpy()
    arr = np.asarray(x)
    if arr.ndim != 4:
        raise ValueError(f"layoutconv expects a 4D tensor, got ndim={arr.ndim}")
    if arr.dtype.hasobject:
        raise LayoutConvError(
            "layoutconv supports numeric/fixed-size tensor dtypes "
            "(int/uint/float/complex), not object arrays")
    axes_tuple = tuple(int(a) for a in axes)
    if len(axes_tuple) != 4 or sorted(axes_tuple) != [0, 1, 2, 3]:
        raise ValueError("axes must be a permutation of (0, 1, 2, 3)")

    itemsize = int(arr.dtype.itemsize)
    src_shape = tuple(int(v) for v in arr.shape)
    dst_shape = tuple(src_shape[p] for p in axes_tuple)
    src_strides = tuple(int(s) // itemsize for s in arr.strides)
    dst = np.empty(dst_shape, dtype=arr.dtype)
    dst_strides = tuple(int(s) // itemsize for s in dst.strides)

    _call_permute(
        arr.ctypes.data, dst.ctypes.data, src_shape, dst_shape,
        src_strides, dst_strides, axes_tuple, itemsize,
        _resolve_threads(threads),
    )
    return dst


def convert(x: Any, src_layout: str, dst_layout: str, *,
            threads: int | None = None, out: Any = None) -> Any:
    """Convert a 4D tensor between ``src_layout`` and ``dst_layout``.

    Parameters
    ----------
    x : numpy.ndarray
        4D tensor. May be non-contiguous (e.g. a slice or a transposed view).
        Its contents are never modified.
    src_layout, dst_layout : str
        One of ``"NCHW"`` or ``"NHWC"`` (case/separator insensitive).
    threads : int
        Worker thread hint; ``0`` lets the native runtime decide.
    out : numpy.ndarray, optional
        Pre-allocated C-contiguous destination with the correct shape/dtype.

    Returns
    -------
    numpy.ndarray
        New C-contiguous tensor in ``dst_layout`` (or ``out`` when provided).
    """
    np = _numpy()
    source = _normalize_layout(src_layout)
    target = _normalize_layout(dst_layout)
    perm = _PERMUTATIONS[(source, target)]

    arr = np.asarray(x)
    if arr.ndim != 4:
        raise ValueError(
            f"layoutconv expects a 4D tensor in {source} order, got ndim={arr.ndim}"
        )
    if arr.dtype.hasobject:
        raise LayoutConvError(
            "layoutconv supports numeric/fixed-size tensor dtypes "
            "(int/uint/float/complex), not object arrays")

    itemsize = int(arr.dtype.itemsize)
    src_shape = tuple(int(v) for v in arr.shape)
    dst_shape = tuple(src_shape[p] for p in perm)
    src_strides = tuple(int(s) // itemsize for s in arr.strides)

    if out is None:
        dst = np.empty(dst_shape, dtype=arr.dtype)
    else:
        dst = np.asarray(out)
        if dst.shape != dst_shape:
            raise ValueError(
                f"out shape {dst.shape} does not match expected {dst_shape}"
            )
        if dst.dtype != arr.dtype:
            raise TypeError(
                f"out dtype {dst.dtype} does not match input dtype {arr.dtype}"
            )
        if not dst.flags.c_contiguous:
            raise ValueError("out must be C-contiguous")

    dst_strides = tuple(int(s) // itemsize for s in dst.strides)
    _call_permute(
        arr.ctypes.data, dst.ctypes.data, src_shape, dst_shape,
        src_strides, dst_strides, perm, itemsize, _resolve_threads(threads),
    )
    return dst


def convert_layout(x: Any, src_layout: str, dst_layout: str,
                   *, threads: int | None = None, out: Any = None) -> Any:
    """Alias for :func:`convert`."""
    return convert(x, src_layout, dst_layout, threads=threads, out=out)


def nchw_to_nhwc(x: Any, *, threads: int | None = None,
                 out: Any = None) -> Any:
    """Convert an NCHW tensor to a C-contiguous NHWC tensor."""
    return convert(x, NCHW, NHWC, threads=threads, out=out)


def nhwc_to_nchw(x: Any, *, threads: int | None = None,
                 out: Any = None) -> Any:
    """Convert an NHWC tensor to a C-contiguous NCHW tensor."""
    return convert(x, NHWC, NCHW, threads=threads, out=out)


def version() -> str:
    """Return the native library version string."""
    return load_library().layoutconv_version().decode("ascii")


def default_threads() -> int:
    """Return the number of worker threads the native kernel uses by default."""
    return int(load_library().layoutconv_default_threads())
