"""Bounded-memory, boundary-safe HTTP/1.1 chunked transfer decoder."""

from .decoder import (
    DEFAULT_MAX_LINE_SIZE,
    DEFAULT_MAX_TRAILER_SIZE,
    DEFAULT_READ_SIZE,
    ChunkedDecodeError,
    ChunkedDecoder,
    InvalidChunkSize,
    InvalidLineEnding,
    InvalidTrailer,
    LineTooLong,
    TruncatedStream,
    decode,
    iter_chunks,
    iter_file,
)
from .encoder import encode, encode_chunk, iter_wire

__all__ = [
    "DEFAULT_MAX_LINE_SIZE",
    "DEFAULT_MAX_TRAILER_SIZE",
    "DEFAULT_READ_SIZE",
    "ChunkedDecodeError",
    "ChunkedDecoder",
    "InvalidChunkSize",
    "InvalidLineEnding",
    "InvalidTrailer",
    "LineTooLong",
    "TruncatedStream",
    "decode",
    "iter_chunks",
    "iter_file",
    "encode",
    "encode_chunk",
    "iter_wire",
]

__version__ = "0.1.0"
