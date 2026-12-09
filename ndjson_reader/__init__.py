"""Bounded-memory NDJSON stream reader."""

from .errors import (
    NDJSONDecodeError,
    NDJSONError,
    NDJSONLineTooLongError,
    NDJSONParseError,
    NDJSONStateError,
)
from .reader import NDJSONReader, iter_records, read_records

__all__ = [
    "NDJSONDecodeError",
    "NDJSONError",
    "NDJSONLineTooLongError",
    "NDJSONParseError",
    "NDJSONReader",
    "NDJSONStateError",
    "iter_records",
    "read_records",
]

__version__ = "0.1.0"
