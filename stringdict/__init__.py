"""Stable, persistent string-to-ID dictionary with a native bulk scanner."""

from ._native import IDBuffer, NativeLibraryError, build_library, load_library
from .core import RecordInfo, StringDictionary, StringDictionaryError, UnknownTokenError

__version__ = "1.0.0"

__all__ = [
    "IDBuffer",
    "NativeLibraryError",
    "RecordInfo",
    "StringDictionary",
    "StringDictionaryError",
    "UnknownTokenError",
    "build_library",
    "load_library",
]
