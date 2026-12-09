"""ctypes binding to the layoutconv C ABI.

The native library is built from ``cpp/layout_conv.cpp`` by
``tools/build_native.py`` (g++/clang++, C++17, optional OpenMP). The loader
searches the usual build locations and, as a last resort, invokes the build
script automatically so that ``import layoutconv`` works from a fresh checkout.
"""
from __future__ import annotations

import ctypes
import os
import subprocess
import sys
import threading
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
ROOT = PACKAGE_DIR.parent

_LIB_LOCK = threading.Lock()
_LIB: ctypes.CDLL | None = None

_LIB_NAMES = ("liblayoutconv.so", "liblayoutconv.dylib", "layoutconv.dll")


def _candidate_paths() -> list[Path]:
    candidates: list[Path] = []
    env_lib = os.environ.get("LAYOUTCONV_LIB")
    if env_lib:
        candidates.append(Path(env_lib))
    search_dirs = [
        ROOT / "build",
        ROOT / "build-python",
        ROOT / "lib",
        PACKAGE_DIR / "_lib",
        PACKAGE_DIR,
    ]
    for directory in search_dirs:
        for name in _LIB_NAMES:
            candidates.append(directory / name)
    return candidates


def _build_native() -> None:
    script = ROOT / "tools" / "build_native.py"
    if not script.is_file():
        raise RuntimeError(
            "layoutconv native library is missing and build script not found "
            f"at {script}; run `make lib` or `python3 tools/build_native.py`"
        )
    subprocess.run([sys.executable, str(script)], check=True, cwd=str(ROOT))


def _configure(lib: ctypes.CDLL) -> None:
    int64_ptr = ctypes.POINTER(ctypes.c_int64)
    int_ptr = ctypes.POINTER(ctypes.c_int)
    lib.layoutconv_permute4.argtypes = [
        ctypes.c_void_p,  # src
        ctypes.c_void_p,  # dst
        int64_ptr,        # src_shape[4]
        int64_ptr,        # dst_shape[4]
        int64_ptr,        # src_strides[4]
        int64_ptr,        # dst_strides[4]
        int_ptr,          # perm[4]
        ctypes.c_int,     # itemsize
        ctypes.c_int,     # num_threads
        ctypes.c_char_p, # err buffer
        ctypes.c_int,    # err capacity
    ]
    lib.layoutconv_permute4.restype = ctypes.c_int
    lib.layoutconv_version.argtypes = []
    lib.layoutconv_version.restype = ctypes.c_char_p
    lib.layoutconv_default_threads.argtypes = []
    lib.layoutconv_default_threads.restype = ctypes.c_int


def load_library() -> ctypes.CDLL:
    """Return the configured native library handle (process-wide singleton)."""
    global _LIB
    if _LIB is not None:
        return _LIB
    with _LIB_LOCK:
        if _LIB is not None:
            return _LIB

        loaded: ctypes.CDLL | None = None
        for candidate in _candidate_paths():
            if candidate.is_file():
                loaded = ctypes.CDLL(str(candidate))
                break

        if loaded is None:
            _build_native()
            for candidate in _candidate_paths():
                if candidate.is_file():
                    loaded = ctypes.CDLL(str(candidate))
                    break

        if loaded is None:
            raise RuntimeError("layoutconv: native library could not be loaded")

        _configure(loaded)
        _LIB = loaded
        return loaded


def native_version() -> str:
    return load_library().layoutconv_version().decode("ascii")


def native_default_threads() -> int:
    return int(load_library().layoutconv_default_threads())
