"""Versioned deterministic random stream used by every resample.

Each resample owns an independent SplitMix64 stream derived only from the
root seed and its resample id.  Work partitioning, worker scheduling, and
resume points therefore cannot change generated indices.
"""

from __future__ import annotations

import hashlib

MASK64 = (1 << 64) - 1
GOLDEN = 0x9E3779B97F4A7C15
RNG_ALGORITHM = "splitmix64-resample-v1"


def coerce_seed(seed: int | str | bytes) -> int:
    if isinstance(seed, bool):
        raise TypeError("seed must be an integer, string, or bytes, not bool")
    if isinstance(seed, int):
        return seed & MASK64
    if isinstance(seed, str):
        return int.from_bytes(hashlib.sha256(seed.encode("utf-8")).digest()[:8], "little")
    if isinstance(seed, bytes):
        return int.from_bytes(hashlib.sha256(seed).digest()[:8], "little")
    raise TypeError("seed must be an integer, string, or bytes")


def mix64(value: int) -> int:
    value = (value ^ (value >> 30)) * 0xBF58476D1CE4E5B9 & MASK64
    value = (value ^ (value >> 27)) * 0x94D049BB133111EB & MASK64
    return value ^ (value >> 31)


def initial_state(seed: int, resample_id: int) -> int:
    """Return the first SplitMix64 stream state for one resample."""
    base = mix64(seed)
    offset = ((resample_id + 1) * GOLDEN) & MASK64
    return mix64((base + offset) & MASK64)


def next_index(state: int, sample_size: int) -> tuple[int, int]:
    """Advance one stream step and return ``(index, next_state)``."""
    state = (state + GOLDEN) & MASK64
    return mix64(state) % sample_size, state


def resample_indices(
    sample_size: int,
    resample_id: int,
    seed: int,
) -> tuple[int, ...]:
    """Materialize one resample plan; intended for audit, not hot loops."""
    if sample_size <= 0:
        raise ValueError("sample_size must be positive")
    if resample_id < 0:
        raise ValueError("resample_id must be non-negative")
    state = initial_state(seed, resample_id)
    indices: list[int] = []
    for _ in range(sample_size):
        index, state = next_index(state, sample_size)
        indices.append(index)
    return tuple(indices)
