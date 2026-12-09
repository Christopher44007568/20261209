"""Deterministic 64-bit hashing used for shard routing and table slots."""

from __future__ import annotations

MASK64 = (1 << 64) - 1
MISSING_ID = -1

# SplitMix64 constants.
_GOLDEN = 0x9E3779B97F4A7C15
_MULTIPLIER_1 = 0xBF58476D1CE4E5B9
_MULTIPLIER_2 = 0x94D049BB133111EB


def splitmix64(value: int, seed: int = 0) -> int:
    """Return a stable, well-distributed unsigned 64-bit hash."""
    x = (int(value) + int(seed) + _GOLDEN) & MASK64
    x = ((x ^ (x >> 30)) * _MULTIPLIER_1) & MASK64
    x = ((x ^ (x >> 27)) * _MULTIPLIER_2) & MASK64
    return x ^ (x >> 31)


def stable_shard(feature_id: int, num_shards: int, seed: int = 0) -> int:
    """Route an exact feature ID to a stable worker/shard index."""
    if num_shards <= 0:
        raise ValueError("num_shards must be positive")
    return splitmix64(feature_id, seed) % num_shards


def default_slot_hash(feature_id: int, capacity: int, seed: int = 0) -> int:
    """Hash an exact ID into an open-addressing table slot."""
    if capacity <= 0:
        raise ValueError("capacity must be positive")
    return splitmix64(feature_id, seed ^ 0x5EED_1234) % capacity
