"""Streaming CommonMark parser with chunk-invariant AST and events."""

from .model import (
    Diagnostic,
    Document,
    Event,
    Node,
    ParseError,
    canonical_json,
    coalesce_events,
    event_digest,
)
from .parser import (
    DEFAULT_CHUNK_SIZE,
    MarkdownParser,
    ParserOptions,
    iter_events,
    iter_file_events,
    parse,
    parse_document,
    parse_events,
    stream_events,
)

__all__ = [
    "DEFAULT_CHUNK_SIZE",
    "Diagnostic",
    "Document",
    "Event",
    "MarkdownParser",
    "Node",
    "ParseError",
    "ParserOptions",
    "canonical_json",
    "coalesce_events",
    "event_digest",
    "iter_events",
    "iter_file_events",
    "parse",
    "parse_document",
    "parse_events",
    "stream_events",
]

__version__ = "0.1.0"
