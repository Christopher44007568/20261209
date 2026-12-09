"""ctypes binding and automatic release build for the Rust rolling hash."""

from __future__ import annotations

import ctypes
import os
import platform
import shutil
import subprocess
from array import array
from functools import lru_cache
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
REPO_ROOT = PACKAGE_DIR.parent
MANIFEST = REPO_ROOT / "rust_rollsum" / "Cargo.toml"

ERR_OK = 0
ERR_NULL = 1
ERR_CAPACITY = 3

ERROR_NAMES = {
    ERR_NULL: "null pointer passed to Rust",
    ERR_CAPACITY: "output buffer is too small",
}


def library_name() -> str:
    system = platform.system()
    if system == "Darwin":
        return "librust_rollsum.dylib"
    if system == "Windows":
        return "rust_rollsum.dll"
    return "librust_rollsum.so"


def _candidate_paths() -> list[Path]:
    name = library_name()
    candidates = []
    configured = os.environ.get("ROLLSUM_LIBRARY")
    if configured:
        candidates.append(Path(configured))
    candidates.append(PACKAGE_DIR / "_lib" / name)
    candidates.append(REPO_ROOT / "rust_rollsum" / "target" / "release" / name)
    candidates.append(REPO_ROOT / "rust_rollsum" / "target" / "debug" / name)
    return candidates


def _build_release() -> None:
    cargo = shutil.which("cargo")
    if cargo is None:
        raise RuntimeError(
            "Rust rolling hash library is missing and `cargo` is not installed; "
            "run `./scripts/build_rust.sh` first"
        )
    subprocess.run(
        [cargo, "build", "--release", "--manifest-path", str(MANIFEST)],
        cwd=REPO_ROOT,
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )


def _locate_library() -> Path:
    for candidate in _candidate_paths():
        if candidate.is_file():
            return candidate
    _build_release()
    for candidate in _candidate_paths():
        if candidate.is_file():
            return candidate
    raise RuntimeError("cargo completed but the Rust rolling hash library was not found")


def check_status(status: int) -> None:
    if status == ERR_OK:
        return
    detail = ERROR_NAMES.get(status, f"unknown Rust error code {status}")
    raise RuntimeError(detail)


def checked_u64_array(length: int) -> array:
    if length < 0:
        raise ValueError("length must be non-negative")
    if array("Q").itemsize != 8:
        raise RuntimeError("this platform does not provide 8-byte array('Q')")
    return array("Q", [0]) * length


def data_pointer(data: object) -> tuple[ctypes.c_void_p, object, int]:
    if isinstance(data, str):
        raise TypeError("rolling hash input must be bytes-like, not str")
    if isinstance(data, bytes):
        return ctypes.cast(ctypes.c_char_p(data), ctypes.c_void_p), data, len(data)
    if isinstance(data, bytearray):
        if not data:
            return ctypes.c_void_p(), data, 0
        buffer = (ctypes.c_ubyte * len(data)).from_buffer(data)
        return ctypes.cast(buffer, ctypes.c_void_p), (data, buffer), len(data)

    view = memoryview(data)
    if view.ndim != 1 or view.format not in ("B", "b", "c") or not view.c_contiguous:
        view = memoryview(view.tobytes())
    if view.nbytes == 0:
        return ctypes.c_void_p(), view, 0
    if view.readonly:
        raw = view.tobytes()
        return ctypes.cast(ctypes.c_char_p(raw), ctypes.c_void_p), raw, len(raw)
    buffer = (ctypes.c_ubyte * view.nbytes).from_buffer(view)
    return ctypes.cast(buffer, ctypes.c_void_p), (view, buffer), view.nbytes


def u64_pointer(values: array) -> ctypes.POINTER(ctypes.c_uint64):
    if len(values) == 0:
        return ctypes.POINTER(ctypes.c_uint64)()
    return (ctypes.c_uint64 * len(values)).from_buffer(values)


@lru_cache(maxsize=1)
def load_library() -> ctypes.CDLL:
    lib = ctypes.CDLL(str(_locate_library()))
    void_pointer = ctypes.c_void_p
    u64 = ctypes.c_uint64
    size = ctypes.c_size_t
    integer = ctypes.c_int

    lib.rollsum_create.argtypes = [u64, ctypes.POINTER(void_pointer)]
    lib.rollsum_create.restype = integer
    lib.rollsum_free.argtypes = [void_pointer]
    lib.rollsum_free.restype = None
    lib.rollsum_reset.argtypes = [void_pointer]
    lib.rollsum_reset.restype = integer
    lib.rollsum_update.argtypes = [void_pointer, void_pointer, size, void_pointer, size]
    lib.rollsum_update.restype = integer
    lib.rollsum_update_many.argtypes = [
        void_pointer,
        ctypes.POINTER(void_pointer),
        ctypes.POINTER(size),
        size,
        ctypes.POINTER(u64),
    ]
    lib.rollsum_update_many.restype = integer
    lib.rollsum_digest.argtypes = [void_pointer, ctypes.POINTER(u64)]
    lib.rollsum_digest.restype = integer
    lib.rollsum_len.argtypes = [void_pointer, ctypes.POINTER(u64)]
    lib.rollsum_len.restype = integer
    lib.rollsum_seed.argtypes = [void_pointer, ctypes.POINTER(u64)]
    lib.rollsum_seed.restype = integer
    lib.rollsum_hash_batch.argtypes = [void_pointer, size, u64, void_pointer, size]
    lib.rollsum_hash_batch.restype = integer
    lib.rollsum_final.argtypes = [void_pointer, size, u64, ctypes.POINTER(u64)]
    lib.rollsum_final.restype = integer
    return lib
