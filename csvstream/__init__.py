"""Bounded-memory, chunk-safe CSV parsing."""

from .parser import (
    CSVParser,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_ENCODING,
    StreamingCSVParser,
    iter_bytes,
    iter_file,
    iter_records,
    iter_string,
    parse_csv,
    parse_file,
)

__all__ = [
    "CSVParser",
    "DEFAULT_CHUNK_SIZE",
    "DEFAULT_ENCODING",
    "StreamingCSVParser",
    "iter_bytes",
    "iter_file",
    "iter_records",
    "iter_string",
    "parse_csv",
    "parse_file",
]

__version__ = "0.1.0"
