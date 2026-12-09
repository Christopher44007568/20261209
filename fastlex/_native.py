from __future__ import annotations

import ctypes
import os
import subprocess
import threading
from pathlib import Path

_PACKAGE_DIR = Path(__file__).resolve().parent
_ROOT = _PACKAGE_DIR.parent
_BUILD_DIR = Path(os.environ.get("FASTLEX_BUILD_DIR", _ROOT / "build-python"))
_LIB_LOCK = threading.Lock()
_LIB = None


class _Input(ctypes.Structure):
    _fields_ = [
        ("data", ctypes.POINTER(ctypes.c_uint8)),
        ("length", ctypes.c_uint64),
    ]


class _Options(ctypes.Structure):
    _fields_ = [
        ("include_whitespace", ctypes.c_uint8),
        ("include_eof", ctypes.c_uint8),
        ("collect_diagnostics", ctypes.c_uint8),
        ("validate_utf8", ctypes.c_uint8),
    ]


class TokenRecord(ctypes.Structure):
    _fields_ = [
        ("kind", ctypes.c_uint8),
        ("reserved", ctypes.c_uint8),
        ("flags", ctypes.c_uint16),
        ("start", ctypes.c_uint32),
        ("end", ctypes.c_uint32),
        ("char_start", ctypes.c_uint32),
        ("char_end", ctypes.c_uint32),
    ]


class DiagnosticRecord(ctypes.Structure):
    _fields_ = [
        ("code", ctypes.c_uint8),
        ("reserved", ctypes.c_uint8 * 3),
        ("start", ctypes.c_uint32),
        ("end", ctypes.c_uint32),
        ("char_start", ctypes.c_uint32),
        ("char_end", ctypes.c_uint32),
    ]


class _Result(ctypes.Structure):
    _fields_ = [
        ("input_bytes", ctypes.c_uint32),
        ("token_offset", ctypes.c_uint32),
        ("token_count", ctypes.c_uint32),
        ("diagnostic_offset", ctypes.c_uint32),
        ("diagnostic_count", ctypes.c_uint32),
    ]


class _BatchOutput(ctypes.Structure):
    _fields_ = [
        ("result_count", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32),
        ("results", ctypes.POINTER(_Result)),
        ("tokens", ctypes.POINTER(TokenRecord)),
        ("diagnostics", ctypes.POINTER(DiagnosticRecord)),
        ("token_count", ctypes.c_uint64),
        ("diagnostic_count", ctypes.c_uint64),
    ]


class _ResultView(ctypes.Structure):
    _fields_ = [
        ("tokens", ctypes.POINTER(TokenRecord)),
        ("diagnostics", ctypes.POINTER(DiagnosticRecord)),
        ("input_bytes", ctypes.c_uint32),
        ("token_count", ctypes.c_uint32),
        ("diagnostic_count", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32),
    ]


class _ViewOutput(ctypes.Structure):
    _fields_ = [
        ("result_count", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32),
        ("results", ctypes.POINTER(_ResultView)),
        ("owner", ctypes.c_void_p),
    ]


def _library_candidates() -> list[Path]:
    explicit = os.environ.get("FASTLEX_LIB")
    if explicit:
        return [Path(explicit)]
    names = ["libfastlex.so", "libfastlex.dylib", "fastlex.dll"]
    roots = [
        _PACKAGE_DIR,
        _BUILD_DIR,
        _BUILD_DIR / "Release",
        _ROOT / "build",
        _ROOT / "build" / "Release",
    ]
    return [root / name for root in roots for name in names]


def _find_library() -> Path | None:
    for candidate in _library_candidates():
        if candidate.is_file():
            return candidate
    return None


def _library_is_stale(path: Path) -> bool:
    if os.environ.get("FASTLEX_LIB") or not (_ROOT / "CMakeLists.txt").is_file():
        return False
    try:
        library_mtime = path.stat().st_mtime
        candidates = [_ROOT / "CMakeLists.txt"]
        candidates.extend((_ROOT / "src").glob("*.cpp"))
        candidates.extend((_ROOT / "src").glob("*.h"))
        candidates.extend((_ROOT / "include").rglob("*.h"))
        return any(item.stat().st_mtime > library_mtime for item in candidates)
    except OSError:
        return False


def _build_library() -> Path:
    build = _BUILD_DIR
    build.mkdir(parents=True, exist_ok=True)
    configure = [
        "cmake",
        "-S",
        str(_ROOT),
        "-B",
        str(build),
        "-DCMAKE_BUILD_TYPE=Release",
        "-DFASTLEX_BUILD_TESTS=OFF",
        "-DFASTLEX_BUILD_BENCH=OFF",
    ]
    compile_cmd = ["cmake", "--build", str(build), "--target", "fastlex_shared",
                   "--parallel"]
    try:
        subprocess.run(configure, check=True, stdout=subprocess.PIPE,
                       stderr=subprocess.STDOUT, text=True)
        subprocess.run(compile_cmd, check=True, stdout=subprocess.PIPE,
                       stderr=subprocess.STDOUT, text=True)
    except FileNotFoundError as exc:
        raise ImportError(
            "fastlex requires CMake and a C++17 compiler to build "
            "libfastlex.so"
        ) from exc
    except subprocess.CalledProcessError as exc:
        raise ImportError(f"failed to build libfastlex.so:\n{exc.stdout}") from exc
    for name in ("libfastlex.so", "libfastlex.dylib", "fastlex.dll"):
        found = build / name
        if found.is_file():
            return found
    raise ImportError(f"libfastlex.so was not produced in {build}")


def load_library():
    global _LIB
    if _LIB is not None:
        return _LIB
    with _LIB_LOCK:
        if _LIB is not None:
            return _LIB
        path = _find_library()
        if path is None or _library_is_stale(path):
            path = _build_library()
        lib = ctypes.CDLL(str(path))
        lib.fastlex_scan_batch.argtypes = [
            ctypes.POINTER(_Input),
            ctypes.c_uint32,
            ctypes.POINTER(_Options),
            ctypes.POINTER(_BatchOutput),
            ctypes.c_char_p,
            ctypes.c_uint32,
        ]
        lib.fastlex_scan_batch.restype = ctypes.c_int
        lib.fastlex_free_batch.argtypes = [ctypes.POINTER(_BatchOutput)]
        lib.fastlex_free_batch.restype = None
        lib.fastlex_scan_batch_view.argtypes = [
            ctypes.POINTER(_Input),
            ctypes.c_uint32,
            ctypes.POINTER(_Options),
            ctypes.POINTER(_ViewOutput),
            ctypes.c_char_p,
            ctypes.c_uint32,
        ]
        lib.fastlex_scan_batch_view.restype = ctypes.c_int
        lib.fastlex_free_batch_view.argtypes = [ctypes.POINTER(_ViewOutput)]
        lib.fastlex_free_batch_view.restype = None
        lib.fastlex_decode_string.argtypes = [
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_uint32,
            ctypes.c_uint8,
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_uint16),
        ]
        lib.fastlex_decode_string.restype = ctypes.c_int
        lib.fastlex_version.argtypes = []
        lib.fastlex_version.restype = ctypes.c_char_p
        _LIB = lib
        return lib


def version() -> str:
    return load_library().fastlex_version().decode("ascii")


def scan_batch(encoded: list[bytes], *, include_whitespace: bool = False,
               include_eof: bool = False, collect_diagnostics: bool = True,
               validate_utf8: bool = True):
    """Returns ([(token_view, diagnostic_view, input_bytes)], owner_views)."""
    lib = load_library()
    count = len(encoded)
    if count > 0xFFFFFFFF:
        raise ValueError("a batch may contain at most 2^32-1 inputs")

    input_array = (_Input * count)() if count else None
    holders: list[ctypes.c_char_p] = []
    for index, item in enumerate(encoded):
        if len(item) > 0xFFFFFFFF:
            raise ValueError(
                f"input {index} exceeds the 32-bit per-document limit"
            )
        holder = ctypes.c_char_p(item)
        holders.append(holder)
        input_array[index] = _Input(
            ctypes.cast(holder, ctypes.POINTER(ctypes.c_uint8)), len(item)
        )

    options = _Options(
        int(include_whitespace),
        int(include_eof),
        int(collect_diagnostics),
        int(validate_utf8),
    )
    output = _ViewOutput()
    error = ctypes.create_string_buffer(512)
    transferred = False
    try:
        status = lib.fastlex_scan_batch_view(
            input_array, count, ctypes.byref(options), ctypes.byref(output),
            error, len(error),
        )
        if status != 0:
            message = error.value.decode("utf-8", "replace") or f"status {status}"
            raise RuntimeError(f"fastlex batch scan failed: {message}")

        owner = _NativeViewOwner(lib, output)
        views = []
        for index in range(output.result_count):
            record = output.results[index]
            views.append((
                _borrow_records(record.tokens, record.token_count, owner),
                _borrow_records(
                    record.diagnostics, record.diagnostic_count, owner
                ),
                record.input_bytes,
            ))
        transferred = True
        return views
    finally:
        if not transferred:
            lib.fastlex_free_batch_view(ctypes.byref(output))


def _borrow_records(pointer, count: int, owner):
    if count == 0:
        return memoryview(b"")
    byte_count = count * ctypes.sizeof(pointer._type_)
    array = (ctypes.c_uint8 * byte_count).from_address(
        ctypes.addressof(pointer.contents)
    )
    array.owner = owner
    return memoryview(array)


class _NativeViewOwner:
    __slots__ = ("_lib", "_output", "_freed")

    def __init__(self, lib, output):
        self._lib = lib
        self._output = output
        self._freed = False

    def free(self):
        if not self._freed:
            self._freed = True
            self._lib.fastlex_free_batch_view(ctypes.byref(self._output))

    def __del__(self):
        try:
            self.free()
        except Exception:
            pass


class DecodeResult:
    __slots__ = ("text", "flags", "strict_ok")

    def __init__(self, text: str, flags: int, strict_ok: bool):
        self.text = text
        self.flags = flags
        self.strict_ok = strict_ok


def decode_string(raw: bytes, *, strict: bool = False) -> DecodeResult:
    lib = load_library()
    if len(raw) > 0xFFFFFFFF:
        raise ValueError("string literal exceeds the 32-bit limit")
    capacity = max(16, len(raw) + 4)
    source = ctypes.c_char_p(raw)
    for _ in range(3):
        output = (ctypes.c_uint8 * capacity)()
        output_length = ctypes.c_uint32()
        flags = ctypes.c_uint16()
        status = lib.fastlex_decode_string(
            ctypes.cast(source, ctypes.POINTER(ctypes.c_uint8)),
            len(raw),
            int(strict),
            output,
            capacity,
            ctypes.byref(output_length),
            ctypes.byref(flags),
        )
        if status == -5 and output_length.value > capacity:
            capacity = output_length.value + 1
            continue
        if status < 0:
            raise RuntimeError(f"fastlex string decode failed: {status}")
        data = bytes(output[:output_length.value])
        return DecodeResult(
            data.decode("utf-8", "replace"),
            flags.value,
            status == 0,
        )
    raise RuntimeError("fastlex string decode did not fit its output buffer")


TOKEN_RECORD_SIZE = ctypes.sizeof(TokenRecord)
DIAGNOSTIC_RECORD_SIZE = ctypes.sizeof(DiagnosticRecord)

__all__ = [
    "DIAGNOSTIC_RECORD_SIZE",
    "TOKEN_RECORD_SIZE",
    "load_library",
    "scan_batch",
    "version",
]
