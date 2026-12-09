"""Exceptions raised by the streaming NDJSON reader."""

from __future__ import annotations

from typing import Optional


class NDJSONError(ValueError):
    """Base class for errors tied to a specific position in the input."""

    def __init__(
        self,
        message: str,
        *,
        line_number: int,
        record_number: int,
        byte_offset: int,
        column: Optional[int] = None,
    ) -> None:
        self.line_number = line_number
        self.record_number = record_number
        self.byte_offset = byte_offset
        self.column = column
        location = f"line {line_number}, record {record_number}, byte {byte_offset}"
        if column is not None:
            location += f", column {column}"
        self.message = message
        super().__init__(f"{message} ({location})")


class NDJSONDecodeError(NDJSONError, UnicodeError):
    """A line is not valid UTF-8.

    ``byte_offset`` is zero-based and points into the complete input stream.
    ``column`` is one-based and counts Unicode characters before the error.
    """


class NDJSONParseError(NDJSONError):
    """A line is valid UTF-8 but not a valid JSON value."""


class NDJSONLineTooLongError(NDJSONError):
    """The configured maximum length for one line was exceeded."""


class NDJSONStateError(RuntimeError):
    """The reader was used in an invalid state or after another error."""
