"""ctypes binding for ``liblinearpost.so``.

The shared library is built on demand with ``build.sh`` if no pre-built
artifact is present, so the package works straight from a fresh checkout as
long as a C++ compiler (``g++``) is available.
"""

from __future__ import annotations

import ctypes
import os
import subprocess
import sys
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
ROOT_DIR = PACKAGE_DIR.parent
SRC_DIR = ROOT_DIR / "src"
LIB_NAME = "liblinearpost.so" if sys.platform.startswith("linux") else (
    "liblinearpost.dylib" if sys.platform == "darwin" else "linearpost.dll"
)

LIB_CANDIDATES = (
    Path(os.environ.get("LINEARPOST_LIB", "")) if os.environ.get("LINEARPOST_LIB") else None,
    SRC_DIR / LIB_NAME,
    ROOT_DIR / "build" / LIB_NAME,
    PACKAGE_DIR / LIB_NAME,
)

STATUS_MESSAGES = {
    0: "ok",
    -1: "null pointer passed to linearpost entry point",
    -2: "invalid or negative shape dimensions",
    -3: "unsupported dtype (expected float32 or float64)",
    -4: "unknown activation id",
    -5: "row stride is smaller than the feature width",
}

DTYPE_F32 = 0
DTYPE_F64 = 1

ACT_IDENTITY = 0
ACT_RELU = 1
ACT_LEAKY_RELU = 2
ACT_SIGMOID = 3
ACT_TANH = 4
ACT_GELU = 5

ACTIVATION_IDS = {
    "identity": ACT_IDENTITY,
    "none": ACT_IDENTITY,
    "linear": ACT_IDENTITY,
    "relu": ACT_RELU,
    "leaky_relu": ACT_LEAKY_RELU,
    "leakyrelu": ACT_LEAKY_RELU,
    "sigmoid": ACT_SIGMOID,
    "tanh": ACT_TANH,
    "gelu": ACT_GELU,
}


def _build_library() -> Path:
    build_script = ROOT_DIR / "build.sh"
    if not build_script.exists():
        raise FileNotFoundError(
            "liblinearpost shared library not found and build.sh is missing; "
            "run ./build.sh or set LINEARPOST_LIB"
        )
    subprocess.run(["bash", str(build_script)], cwd=str(ROOT_DIR), check=True)
    for candidate in LIB_CANDIDATES:
        if candidate is not None and candidate.exists():
            return candidate
    raise FileNotFoundError("build.sh finished but no liblinearpost artifact was produced")


def _load_library() -> ctypes.CDLL:
    for candidate in LIB_CANDIDATES:
        if candidate is not None and candidate.exists():
            try:
                return ctypes.CDLL(str(candidate))
            except OSError as exc:  # pragma: no cover - defensive
                raise OSError(f"failed to load {candidate}: {exc}") from exc
    return ctypes.CDLL(str(_build_library()))


_lib = _load_library()

_lib.linearpost_apply.argtypes = [
    ctypes.c_void_p,   # x
    ctypes.c_int64,     # n rows
    ctypes.c_int64,     # k features
    ctypes.c_void_p,    # bias
    ctypes.c_void_p,    # y
    ctypes.c_int,       # dtype
    ctypes.c_int,       # activation id
    ctypes.c_double,    # alpha
    ctypes.c_int64,     # ldx
    ctypes.c_int64,     # ldy
]
_lib.linearpost_apply.restype = ctypes.c_int

_lib.linearpost_scratch_bytes.argtypes = []
_lib.linearpost_scratch_bytes.restype = ctypes.c_uint64

_lib.linearpost_status_message.argtypes = [ctypes.c_int]
_lib.linearpost_status_message.restype = ctypes.c_char_p

_lib.linearpost_version.argtypes = []
_lib.linearpost_version.restype = ctypes.c_char_p


def check_status(status: int) -> None:
    """Raise ``ValueError`` for a non-zero native status code."""
    if status == 0:
        return
    native = _lib.linearpost_status_message(status)
    message = native.decode("utf-8") if native else STATUS_MESSAGES.get(status, f"status {status}")
    if status == -1:
        raise ValueError(message)
    raise ValueError(f"linearpost call failed (status {status}): {message}")


def scratch_bytes() -> int:
    """Auxiliary bytes allocated by the native engine for one call (always 0)."""
    return int(_lib.linearpost_scratch_bytes())


def version() -> str:
    return _lib.linearpost_version().decode("utf-8")


def activation_id(name: str | int) -> int:
    if isinstance(name, int):
        if 0 <= name < 6:
            return name
        raise ValueError(f"unknown activation id {name}")
    key = str(name).strip().lower().replace("-", "_")
    if key not in ACTIVATION_IDS:
        raise ValueError(
            f"unknown activation {name!r}; supported: "
            + ", ".join(sorted({k for k in ACTIVATION_IDS if k not in ('none', 'linear', 'leakyrelu')}))
        )
    return ACTIVATION_IDS[key]
