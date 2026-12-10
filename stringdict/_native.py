from __future__ import annotations

import ctypes
import os
import subprocess
from functools import lru_cache
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_DIR.parent
LIBRARY_PATH = PACKAGE_DIR / "libstringdict.so"
NATIVE_SOURCE = PACKAGE_DIR / "native" / "stringdict.c"
BUILD_SCRIPT = PROJECT_ROOT / "build.sh"


class NativeLibraryError(RuntimeError):
    pass


class SDMemoryStats(ctypes.Structure):
    _fields_ = [
        ("table_bytes", ctypes.c_uint64),
        ("record_bytes", ctypes.c_uint64),
        ("pool_capacity_bytes", ctypes.c_uint64),
        ("dictionary_bytes", ctypes.c_uint64),
        ("table_capacity", ctypes.c_uint32),
        ("record_count", ctypes.c_uint32),
        ("record_capacity", ctypes.c_uint32),
        ("pool_used", ctypes.c_uint32),
        ("pool_capacity", ctypes.c_uint32),
    ]


class SDIDBufferStruct(ctypes.Structure):
    _fields_ = [
        ("ids", ctypes.c_void_p),
        ("count", ctypes.c_size_t),
        ("capacity", ctypes.c_size_t),
        ("checksum", ctypes.c_uint64),
    ]


class IDBuffer:
    """Owning compact uint32 ID sequence returned by the native scanner."""

    def __init__(self, library: ctypes.CDLL, handle: ctypes.POINTER(SDIDBufferStruct)):
        self._library = library
        self._handle = handle
        content = handle.contents
        self._data = content.ids
        self.count = content.count
        self.checksum = content.checksum

    @property
    def data_ptr(self) -> int:
        return int(self._data or 0)

    def as_array(self):
        from array import array

        result = array("I")
        if self.count:
            result.frombytes(ctypes.string_at(self.data_ptr, self.count * 4))
        return result

    def to_list(self) -> list[int]:
        return list(self.as_array())

    def __len__(self) -> int:
        return self.count

    def __getitem__(self, index):
        if isinstance(index, slice):
            values = self.as_array()[index]
            return values
        if index < 0:
            index += self.count
        if not 0 <= index < self.count:
            raise IndexError("ID buffer index out of range")
        return ctypes.c_uint32.from_address(self.data_ptr + index * 4).value

    def __del__(self) -> None:
        handle = getattr(self, "_handle", None)
        library = getattr(self, "_library", None)
        if handle is not None and library is not None:
            library.sd_id_buffer_free(handle)
            self._handle = None


def build_library() -> Path:
    if not NATIVE_SOURCE.is_file():
        raise NativeLibraryError(f"native source missing: {NATIVE_SOURCE}")
    if BUILD_SCRIPT.is_file():
        subprocess.run(["bash", str(BUILD_SCRIPT)], cwd=PROJECT_ROOT, check=True)
    else:
        output = LIBRARY_PATH
        command = [
            "gcc", "-std=c11", "-O3", "-fPIC", "-shared",
            str(NATIVE_SOURCE), "-o", str(output),
        ]
        subprocess.run(command, check=True)
    if not LIBRARY_PATH.is_file():
        raise NativeLibraryError(f"native library was not built: {LIBRARY_PATH}")
    return LIBRARY_PATH


@lru_cache(maxsize=1)
def load_library() -> ctypes.CDLL:
    path = LIBRARY_PATH
    if not path.is_file():
        try:
            path = build_library()
        except (OSError, subprocess.CalledProcessError) as error:
            raise NativeLibraryError(
                "StringDictionary native kernel is unavailable. Run `./build.sh` "
                f"from the project root. Original error: {error}"
            ) from error
    try:
        library = ctypes.CDLL(str(path))
    except OSError as error:
        raise NativeLibraryError(f"cannot load {path}: {error}") from error

    library.sd_new.argtypes = [ctypes.c_uint32]
    library.sd_new.restype = ctypes.c_void_p
    library.sd_free.argtypes = [ctypes.c_void_p]
    library.sd_free.restype = None

    key_args = [
        ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_int),
    ]
    library.sd_add_bytes.argtypes = key_args
    library.sd_add_bytes.restype = ctypes.c_int
    library.sd_lookup_bytes.argtypes = key_args[:3] + [
        ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint32),
    ]
    library.sd_lookup_bytes.restype = ctypes.c_int
    library.sd_delete_bytes.argtypes = [
        ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_int),
    ]
    library.sd_delete_bytes.restype = ctypes.c_int

    library.sd_get_text.argtypes = [
        ctypes.c_void_p, ctypes.c_uint32, ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint32),
    ]
    library.sd_get_text.restype = ctypes.c_int

    library.sd_save.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    library.sd_save.restype = ctypes.c_int
    library.sd_load.argtypes = [ctypes.c_char_p]
    library.sd_load.restype = ctypes.c_void_p

    library.sd_memory_stats.argtypes = [ctypes.c_void_p, ctypes.POINTER(SDMemoryStats)]
    library.sd_memory_stats.restype = ctypes.c_int
    for name in ("sd_record_count", "sd_pool_used", "sd_table_capacity"):
        function = getattr(library, name)
        function.argtypes = [ctypes.c_void_p]
        function.restype = ctypes.c_uint32

    stream_args = [
        ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t, ctypes.c_uint8,
        ctypes.c_int, ctypes.c_int,
    ]
    library.sd_encode_stream_alloc.argtypes = stream_args
    library.sd_encode_stream_alloc.restype = ctypes.POINTER(SDIDBufferStruct)
    library.sd_id_buffer_free.argtypes = [ctypes.POINTER(SDIDBufferStruct)]
    library.sd_id_buffer_free.restype = None
    library.sd_id_buffer_data.argtypes = [ctypes.POINTER(SDIDBufferStruct)]
    library.sd_id_buffer_data.restype = ctypes.c_void_p
    library.sd_id_buffer_count.argtypes = [ctypes.POINTER(SDIDBufferStruct)]
    library.sd_id_buffer_count.restype = ctypes.c_size_t
    library.sd_id_buffer_checksum.argtypes = [ctypes.POINTER(SDIDBufferStruct)]
    library.sd_id_buffer_checksum.restype = ctypes.c_uint64

    library.sd_encode_stream_into.argtypes = stream_args + [
        ctypes.c_void_p, ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_uint64),
    ]
    library.sd_encode_stream_into.restype = ctypes.c_int
    library.sd_encode_stream_parallel.argtypes = [
        ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t, ctypes.c_uint8,
        ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_size_t), ctypes.c_uint32,
    ]
    library.sd_encode_stream_parallel.restype = ctypes.c_int
    return library
