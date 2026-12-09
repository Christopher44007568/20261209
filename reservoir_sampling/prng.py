"""Deterministic pseudo-random primitives used by the samplers.

:class:`SplitMix64` is a small, dependency-free, 64-bit PRNG.  Given the same
integer seed it always emits the exact same stream, which makes sampling
reproducible.  The stream depends only on the seed and the number of draws
already consumed, never on how the input is split into chunks.
"""

from __future__ import annotations

_MASK64 = (1 << 64) - 1


class SplitMix64:
    """Counter-based SplitMix64 generator (Java ``SplittableRandom`` mix)."""

    __slots__ = ("_state",)

    def __init__(self, seed: int) -> None:
        self._state = int(seed) & _MASK64

    def next_u64(self) -> int:
        """Return the next unsigned 64-bit integer."""
        state = (self._state + 0x9E3779B97F4A7C15) & _MASK64
        self._state = state
        z = state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _MASK64
        return z ^ (z >> 31)

    def next_unit(self) -> float:
        """Return a uniform float in the open interval ``(0.0, 1.0)``.

        Using the top 53 bits as an unsigned integer guarantees that both
        ``0.0`` and ``1.0`` are excluded, so callers can safely take
        ``log``/``log1p`` of the value or of ``1.0 - value``.
        """
        return ((self.next_u64() >> 11) + 1) / (1 << 53)

    def next_index(self, bound: int) -> int:
        """Return a uniform integer in ``range(bound)``."""
        return self.next_u64() % bound
