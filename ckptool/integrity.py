"""Hashing helpers for checkpoint integrity."""

from __future__ import annotations

import hashlib

import numpy as np


def sha256_bytes(data: bytes | memoryview) -> str:
    return hashlib.sha256(data).hexdigest()


def flat_view(arr) -> memoryview:
    """1-D contiguous byte view of an ndarray (0-d safe)."""
    return memoryview(arr.reshape(arr.size).view(np.uint8).data)


def hash_blocks(data: bytes | memoryview, block_size: int) -> list[str]:
    """sha256 per fixed-size block covering ``data`` (empty data -> one block)."""
    if block_size <= 0:
        raise ValueError("block_size must be positive")
    view = memoryview(data)
    if len(view) == 0:
        return [sha256_bytes(b"")]
    return [
        sha256_bytes(view[start : start + block_size])
        for start in range(0, len(view), block_size)
    ]
