"""Bit-exact pure-Python description of the Rust rolling hash contract."""

from __future__ import annotations

from array import array
from collections.abc import Iterable

MASK = 0xFFFFFFFFFFFFFFFF
DEFAULT_SEED = 0x524F4C4C53554D31

_MIX_A = 0xBF58476D1CE4E5B9
_MIX_B = 0x94D049BB133111EB
_LANE = 0x9E3779B97F4A7C15


def mix64(value: int) -> int:
    value ^= value >> 30
    value = (value * _MIX_A) & MASK
    value ^= value >> 27
    value = (value * _MIX_B) & MASK
    return value ^ (value >> 31)


def hash_table(seed: int) -> list[int]:
    return [mix64(seed ^ ((byte * _LANE) & MASK)) for byte in range(256)]


def reference_rolling_hash(
    data: bytes | bytearray | memoryview,
    seed: int = DEFAULT_SEED,
) -> array:
    table = hash_table(seed)
    state = 0
    out = array("Q")
    for byte in memoryview(data).cast("B"):
        state = ((state << 1) + table[byte]) & MASK
        out.append(state)
    return out


def reference_final_hash(
    data: bytes | bytearray | memoryview,
    seed: int = DEFAULT_SEED,
) -> int:
    table = hash_table(seed)
    state = 0
    for byte in memoryview(data).cast("B"):
        state = ((state << 1) + table[byte]) & MASK
    return state


def reference_chunk_digests(
    chunks: Iterable[bytes | bytearray | memoryview],
    seed: int = DEFAULT_SEED,
) -> array:
    table = hash_table(seed)
    state = 0
    out = array("Q")
    for chunk in chunks:
        for byte in memoryview(chunk).cast("B"):
            state = ((state << 1) + table[byte]) & MASK
        out.append(state)
    return out
