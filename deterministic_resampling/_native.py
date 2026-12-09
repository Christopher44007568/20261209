"""Optional native backend with an automatic, source-equivalent build."""

from __future__ import annotations

import ctypes
import os
import pathlib
import shutil
import subprocess
import sys
import threading

_LOCK = threading.Lock()
_LIBRARY: ctypes.CDLL | None | bool = None
_SOURCE = pathlib.Path(__file__).resolve().with_name("resample.c")
_SUFFIX = ".dylib" if sys.platform == "darwin" else ".dll" if os.name == "nt" else ".so"
_TARGET = pathlib.Path(__file__).resolve().parent / f"_resample{_SUFFIX}"


def _compiler() -> str | None:
    for candidate in (os.environ.get("CC"), "cc", "gcc", "clang"):
        if candidate and shutil.which(candidate):
            return candidate
    return None


def _needs_build() -> bool:
    if not _TARGET.exists() or not _SOURCE.exists():
        return True
    return _TARGET.stat().st_mtime_ns < _SOURCE.stat().st_mtime_ns


def _build() -> pathlib.Path | None:
    compiler = _compiler()
    if compiler is None:
        return None
    temporary = _TARGET.with_name(f"{_TARGET.name}.{os.getpid()}.tmp")
    command = [
        compiler,
        "-O3",
        "-std=c11",
        "-fPIC",
        "-shared",
        "-fno-fast-math",
        "-ffp-contract=off",
        str(_SOURCE),
        "-o",
        str(temporary),
    ]
    try:
        environment = os.environ.copy()
        environment["TMPDIR"] = str(_TARGET.parent)
        completed = subprocess.run(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
            timeout=30,
            env=environment,
        )
        if completed.returncode != 0:
            return None
        os.replace(temporary, _TARGET)
        return _TARGET
    except (OSError, subprocess.SubprocessError):
        return None
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass


def _load() -> ctypes.CDLL | None:
    library_path = _TARGET if not _needs_build() else _build()
    if library_path is None or not library_path.exists():
        return None
    library = ctypes.CDLL(str(library_path))
    library.dr_resample_fill.argtypes = [
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_double),
    ]
    library.dr_resample_fill.restype = ctypes.c_int
    library.dr_sort_doubles.argtypes = [
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_uint64,
    ]
    library.dr_sort_doubles.restype = None
    return library


def library() -> ctypes.CDLL | None:
    """Return the native library, compiling it once when possible."""
    global _LIBRARY
    if _LIBRARY is False or isinstance(_LIBRARY, ctypes.CDLL):
        return _LIBRARY or None
    if os.environ.get("DETERMINISTIC_RESAMPLING_NO_NATIVE") == "1":
        _LIBRARY = False
        return None
    with _LOCK:
        if _LIBRARY is False or isinstance(_LIBRARY, ctypes.CDLL):
            return _LIBRARY or None
        _LIBRARY = _load() or False
        return _LIBRARY or None


def fill(
    sample_address: int,
    sample_size: int,
    start: int,
    stop: int,
    seed: int,
    output_address: int,
) -> None:
    native = library()
    if native is None:
        raise RuntimeError("native resampling backend is unavailable")
    status = native.dr_resample_fill(
        ctypes.cast(sample_address, ctypes.POINTER(ctypes.c_double)),
        sample_size,
        start,
        stop,
        seed,
        ctypes.cast(output_address, ctypes.POINTER(ctypes.c_double)),
    )
    if status != 0:
        raise RuntimeError(f"native resampling failed with status {status}")


def sort(values_address: int, count: int) -> None:
    native = library()
    if native is None:
        raise RuntimeError("native resampling backend is unavailable")
    native.dr_sort_doubles(
        ctypes.cast(values_address, ctypes.POINTER(ctypes.c_double)),
        count,
    )


def build_now() -> bool:
    """Force build/load; useful for installation checks."""
    return library() is not None
