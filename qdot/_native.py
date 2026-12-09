"""Loader and ctypes bindings for the Rust ``librust_qdot`` shared library."""

from __future__ import annotations

import ctypes
import os
import subprocess
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parent.parent
CARGO_DIR = PACKAGE_ROOT / "rust_qdot"

LIB_CANDIDATES = (
    CARGO_DIR / "target" / "release" / "librust_qdot.so",
    CARGO_DIR / "target" / "release" / "librust_qdot.dylib",
    CARGO_DIR / "target" / "release" / "rust_qdot.dll",
)


def _load_library() -> ctypes.CDLL:
    for candidate in LIB_CANDIDATES:
        if candidate.exists():
            return ctypes.CDLL(str(candidate))
    built = _build_library()
    if not built.exists():
        raise FileNotFoundError(
            f"Rust shared library not found under {CARGO_DIR / 'target'}; "
            "run `cargo build --release` inside rust_qdot/ first."
        )
    return ctypes.CDLL(str(built))


def _build_library() -> Path:
    """Build the cdylib on demand; returns the .so/.dylib/.dll path."""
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


_lib = _load_library()

_lib.qdot_batch_f32.argtypes = [
    ctypes.POINTER(ctypes.c_float),
    ctypes.POINTER(ctypes.c_float),
    ctypes.c_size_t,
    ctypes.c_size_t,
    ctypes.c_size_t,
    ctypes.c_size_t,
    ctypes.POINTER(ctypes.c_float),
]
_lib.qdot_batch_f32.restype = ctypes.c_int

_lib.qdot_working_set_bytes.argtypes = [
    ctypes.c_size_t,
    ctypes.c_size_t,
    ctypes.c_size_t,
]
_lib.qdot_working_set_bytes.restype = ctypes.c_uint64

ERROR_MESSAGES = {
    1: "null pointer passed to qdot_batch_f32",
    2: "dim must be non-zero",
    3: "buffer length does not match n * dim",
}


def check_status(status: int) -> None:
    if status != 0:
        raise RuntimeError(ERROR_MESSAGES.get(status, f"unknown qdot error {status}"))


def working_set_bytes(workers: int, chunk: int, dim: int) -> int:
    return int(_lib.qdot_working_set_bytes(workers, chunk, dim))
