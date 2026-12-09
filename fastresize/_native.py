"""ctypes binding to libfastresize.so."""

from __future__ import annotations

import ctypes
import glob
import os

_DTYPE_U8 = 0
_DTYPE_F32 = 1

_lib = None


def _candidate_paths():
    here = os.path.dirname(os.path.abspath(__file__))
    roots = [
        os.environ.get("FASTRESIZE_LIB_DIR", ""),
        os.path.join(here, "..", "src"),
        os.path.join(here, "..", "build"),
        here,
    ]
    names = ("libfastresize.so", "libfastresize.dylib", "fastresize.dll")
    for root in roots:
        if not root:
            continue
        for name in names:
            yield os.path.normpath(os.path.join(root, name))


def load_library():
    global _lib
    if _lib is not None:
        return _lib
    last_error = None
    for path in _candidate_paths():
        if os.path.exists(path):
            try:
                lib = ctypes.CDLL(path)
            except OSError as exc:  # pragma: no cover - defensive
                last_error = exc
                continue
            lib.fastresize_resize.argtypes = [
                ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ]
            lib.fastresize_resize.restype = ctypes.c_int
            _lib = lib
            return lib
    raise OSError(
        "libfastresize shared library not found; run build.sh first. "
        f"Last error: {last_error}"
    )


def dtype_code(dtype):
    import numpy as np

    if dtype == np.uint8:
        return _DTYPE_U8
    if dtype == np.float32:
        return _DTYPE_F32
    raise TypeError(f"unsupported dtype {dtype}; expected uint8 or float32")


def native_resize(src, dst):
    import numpy as np

    lib = load_library()
    if src.ndim == 2:
        src_h, src_w = src.shape
        channels = 1
    elif src.ndim == 3:
        src_h, src_w, channels = src.shape
    else:
        raise ValueError("image must be 2-D (H, W) or 3-D (H, W, C)")
    if dst.ndim != src.ndim:
        raise ValueError("src and dst must have the same number of dimensions")
    dst_h, dst_w = dst.shape[:2]
    if dst.ndim == 3 and dst.shape[2] != channels:
        raise ValueError("src and dst must have the same channel count")
    if dst.dtype != src.dtype:
        raise ValueError("src and dst must have the same dtype")
    if src_h == 0 or src_w == 0 or channels == 0:
        raise ValueError("empty source image is not resizable")
    if dst_h < 0 or dst_w < 0:
        raise ValueError("negative output dimensions")
    if dst_h == 0 or dst_w == 0:
        return dst
    code = dtype_code(src.dtype)
    rc = lib.fastresize_resize(
        src.ctypes.data_as(ctypes.c_void_p),
        int(src_h), int(src_w), int(channels),
        dst.ctypes.data_as(ctypes.c_void_p),
        int(dst_h), int(dst_w), int(code),
    )
    if rc != 0:
        raise RuntimeError(f"native resize failed with code {rc}")
    return dst
