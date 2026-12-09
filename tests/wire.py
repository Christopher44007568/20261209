"""Small multipart/JSON builders shared by the test suite."""

from __future__ import annotations

import json
from typing import Any


def encode_multipart(
    payloads: list[dict[str, Any]],
    *,
    boundary: str = "graphql",
    preamble: bytes = b"",
    lf_only: bool = False,
    headers: bool = True,
) -> bytes:
    newline = b"\n" if lf_only else b"\r\n"
    chunks: list[bytes] = [preamble]
    for index, payload in enumerate(payloads):
        chunks.append(b"--" + boundary.encode() + newline)
        if headers:
            chunks.append(b"Content-Type: application/json" + newline)
        chunks.append(newline)
        chunks.append(
            json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode()
        )
        chunks.append(newline)
    chunks.append(b"--" + boundary.encode() + b"--" + newline)
    return b"".join(chunks)


def split_every(data: bytes, size: int) -> list[bytes]:
    return [data[index : index + size] for index in range(0, len(data), size)]
