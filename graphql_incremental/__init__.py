"""GraphQL incremental response parser.

The public entry points are :class:`IncrementalParser`,
:func:`parse_multipart`, and :func:`parse_payloads`.  Both the legacy
``deferSpec=20220824`` shape (``path``/``label``) and the newer v0.2 shape
(``pending``/``id``/``completed``) are supported.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator
from typing import Any

from .errors import (
    HeaderTooLarge,
    IncompleteResponse,
    IncrementalError,
    InvalidBoundary,
    InvalidHeader,
    InvalidJSONPayload,
    InvalidPath,
    InvalidPayloadShape,
    MissingBoundary,
    MissingIncrementalPatch,
    MultipartError,
    PartTooLarge,
    PayloadError,
    StateError,
    TruncatedMultipart,
)
from .model import IncrementalResponse, PatchRecord, PathSegment, PendingPatch
from .multipart import (
    MultipartDecoder,
    MultipartPart,
    boundary_from_content_type,
    iter_parts,
)
from .parser import IncrementalParser

GraphQLIncrementalParser = IncrementalParser
IncrementalResponseParser = IncrementalParser


def parse_multipart(
    chunks: Iterable[bytes | bytearray | memoryview],
    *,
    content_type: str | None = None,
    boundary: bytes | str | None = None,
    expected_patches: Iterable[Any] | None = None,
    keep_patch_history: bool = False,
    duplicate_window: int = 1024,
) -> IncrementalResponse:
    """Parse an iterable of multipart wire chunks and return the final result."""
    parser = IncrementalParser(
        content_type=content_type,
        boundary=boundary,
        expected_patches=expected_patches,
        keep_patch_history=keep_patch_history,
        duplicate_window=duplicate_window,
    )
    for chunk in chunks:
        parser.feed(chunk)
    return parser.finish()


def parse_payloads(
    payloads: Iterable[dict[str, Any]],
    *,
    expected_patches: Iterable[Any] | None = None,
    keep_patch_history: bool = False,
    duplicate_window: int = 1024,
) -> IncrementalResponse:
    """Merge already-decoded payloads, accepting out-of-order completion."""
    parser = IncrementalParser(
        expected_patches=expected_patches,
        keep_patch_history=keep_patch_history,
        duplicate_window=duplicate_window,
    )
    for payload in payloads:
        parser.feed_payload(payload)
    return parser.finish()


def iter_payloads(
    chunks: Iterable[bytes | bytearray | memoryview],
    *,
    content_type: str | None = None,
    boundary: bytes | str | None = None,
) -> Iterator[dict[str, Any]]:
    """Decode multipart bodies into JSON payloads without merging them."""
    for part in iter_parts(chunks, content_type=content_type, boundary=boundary):
        yield json.loads(part.body.decode("utf-8"))


__all__ = [
    "GraphQLIncrementalParser",
    "IncrementalParser",
    "IncrementalResponse",
    "IncrementalResponseParser",
    "MultipartDecoder",
    "MultipartPart",
    "PatchRecord",
    "PathSegment",
    "PendingPatch",
    "parse_multipart",
    "parse_payloads",
    "iter_payloads",
    "iter_parts",
    "boundary_from_content_type",
    "IncrementalError",
    "MultipartError",
    "MissingBoundary",
    "InvalidBoundary",
    "InvalidHeader",
    "HeaderTooLarge",
    "PartTooLarge",
    "TruncatedMultipart",
    "PayloadError",
    "InvalidJSONPayload",
    "InvalidPayloadShape",
    "InvalidPath",
    "MissingIncrementalPatch",
    "IncompleteResponse",
    "StateError",
]
