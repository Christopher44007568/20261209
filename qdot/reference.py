"""High-precision reference implementations (pure Python, no dependencies).

These routines are intentionally simple and use Python's native float
(IEEE-754 double precision) accumulators. They define the ground truth
that the Rust int8 path is checked against.
"""

from __future__ import annotations

import array
import math


def dot_f64(a: array.array, b: array.array, base: int, dim: int) -> float:
    """Double-precision dot product of one row starting at ``base``."""
    total = 0.0
    end = base + dim
    for i in range(base, end):
        total += float(a[i]) * float(b[i])
    return total


def reference_batch(a: array.array, b: array.array, n: int, dim: int) -> array.array:
    """Reference dot product for all ``n`` row pairs."""
    out = array.array("f", [0.0]) * n
    for row in range(n):
        out[row] = dot_f64(a, b, row * dim, dim)
    return out


def quantize_vector_f64(vector: array.array) -> tuple[float, array.array]:
    """Symmetric int8 quantization, mirroring the Rust encoder in f64."""
    amax = 0.0
    for x in vector:
        ax = abs(float(x))
        if ax > amax:
            amax = ax
    codes = array.array("b", [0]) * len(vector)
    if amax == 0.0 or not math.isfinite(amax):
        return 0.0, codes
    scale = amax / 127.0
    inv = 1.0 / scale
    for i, x in enumerate(vector):
        scaled = max(-127.0, min(127.0, float(x) * inv))
        codes[i] = int(math.floor(scaled + 0.5)) if scaled >= 0 else -int(
            math.floor(-scaled + 0.5)
        )
    return scale, codes


def python_quantized_batch(
    a: array.array, b: array.array, n: int, dim: int
) -> array.array:
    """The old per-call Python workflow, kept as the migration baseline."""
    out = array.array("f", [0.0]) * n
    for row in range(n):
        base = row * dim
        scale_a, codes_a = quantize_vector_f64(a[base:base + dim])
        scale_b, codes_b = quantize_vector_f64(b[base:base + dim])
        integer_dot = sum(x * y for x, y in zip(codes_a, codes_b))
        out[row] = integer_dot * scale_a * scale_b
    return out


class SplitMix64:
    """Deterministic float generator shared with the Rust benchmark."""

    _MASK = 0xFFFFFFFFFFFFFFFF

    def __init__(self, seed: int) -> None:
        self._state = seed & self._MASK

    def next_float(self) -> float:
        self._state = (self._state + 0x9E3779B97F4A7C15) & self._MASK
        z = self._state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & self._MASK
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & self._MASK
        z ^= z >> 31
        return (z >> 11) / float(1 << 53) - 1.0
