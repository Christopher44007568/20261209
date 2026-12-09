"""Loader and ``ctypes`` bindings for the ``librust_indexio`` shared library.

The Rust cdylib is built on demand with ``cargo build --release`` if a
pre-built artifact is not present, so the package works straight from a
fresh checkout as long as a Rust toolchain is installed.
"""

from __future__ import annotations

import ctypes
import os
import subprocess
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parent.parent
CARGO_DIR = PACKAGE_ROOT / "rust_indexio"

LIB_CANDIDATES = (
    CARGO_DIR / "target" / "release" / "librust_indexio.so",
    CARGO_DIR / "target" / "release" / "librust_indexio.dylib",
    CARGO_DIR / "target" / "release" / "rust_indexio.dll",
)


def _build_library() -> Path:
    env = dict(os.environ)
    env.setdefault("CARGO_TERM_COLOR", "never")
    subprocess.run(
        ["cargo", "build", "--release"],
        cwd=CARGO_DIR,
        check=True,
        env=env,
    )
    for candidate in LIB_CANDIDATES:
        if candidate.exists():
            return candidate
    raise FileNotFoundError("cargo build finished but no shared library was produced")


def _load_library() -> ctypes.CDLL:
    for candidate in LIB_CANDIDATES:
        if candidate.exists():
            return ctypes.CDLL(str(candidate))
    built = _build_library()
    return ctypes.CDLL(str(built))


_lib = _load_library()

_lib.indexio_gather_i64.argtypes = [
    ctypes.POINTER(ctypes.c_int64),
    ctypes.c_size_t,
    ctypes.POINTER(ctypes.c_int64),
    ctypes.c_size_t,
    ctypes.POINTER(ctypes.c_int64),
]
_lib.indexio_gather_i64.restype = ctypes.c_int

_lib.indexio_gather_f64.argtypes = [
    ctypes.POINTER(ctypes.c_double),
    ctypes.c_size_t,
    ctypes.POINTER(ctypes.c_int64),
    ctypes.c_size_t,
    ctypes.POINTER(ctypes.c_double),
]
_lib.indexio_gather_f64.restype = ctypes.c_int

_lib.indexio_scatter_i64.argtypes = [
    ctypes.POINTER(ctypes.c_int64),
    ctypes.c_size_t,
    ctypes.POINTER(ctypes.c_int64),
    ctypes.POINTER(ctypes.c_int64),
    ctypes.c_size_t,
]
_lib.indexio_scatter_i64.restype = ctypes.c_int

_lib.indexio_scatter_f64.argtypes = [
    ctypes.POINTER(ctypes.c_double),
    ctypes.c_size_t,
    ctypes.POINTER(ctypes.c_int64),
    ctypes.POINTER(ctypes.c_double),
    ctypes.c_size_t,
]
_lib.indexio_scatter_f64.restype = ctypes.c_int

_lib.indexio_scratch_bytes.argtypes = [ctypes.c_size_t]
_lib.indexio_scratch_bytes.restype = ctypes.c_uint64

_lib.indexio_status_message.argtypes = [ctypes.c_int]
_lib.indexio_status_message.restype = ctypes.c_char_p

STATUS_MESSAGES = {
    0: "ok",
    1: "null pointer passed to an indexio entry point",
    2: "index out of bounds (the whole batch was rejected)",
    3: "values and indices must have the same length",
}


def check_status(status: int) -> None:
    """Raise ``IndexError`` (Python builtin) for a non-zero Rust status."""
    if status == 0:
        return
    native_message = _lib.indexio_status_message(status)
    if native_message:
        message = native_message.decode("utf-8")
    else:
        message = STATUS_MESSAGES.get(status, f"unknown indexio error {status}")
    raise IndexError(message)


def scratch_bytes(batch: int) -> int:
    """Auxiliary bytes the Rust engine allocates for ``batch`` operations."""
    return int(_lib.indexio_scratch_bytes(ctypes.c_size_t(batch)))
