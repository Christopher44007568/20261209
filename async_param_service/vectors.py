"""Small dependency-free vector helpers backed by :mod:`array`."""

from __future__ import annotations

import math
from array import array
from collections.abc import Iterable, Sequence


Vector = array


def vector(values: Iterable[float] | None = None, size: int | None = None,
           fill: float = 0.0) -> Vector:
    """Create a double-precision vector."""
    if values is not None:
        return array("d", values)
    if size is not None:
        return array("d", (fill for _ in range(size)))
    return array("d")


def copy(vec: Sequence[float]) -> Vector:
    return array("d", vec)


def axpy(target: Vector, delta: Sequence[float], scale: float = 1.0) -> None:
    """Apply ``target += scale * delta`` in place."""
    for index, value in enumerate(delta):
        target[index] += scale * value


def scale(vec: Vector, factor: float) -> None:
    for index in range(len(vec)):
        vec[index] *= factor


def norm(vec: Sequence[float]) -> float:
    return math.sqrt(math.fsum(value * value for value in vec))


def relative_distance(left: Sequence[float], right: Sequence[float],
                      reference_scale: float = 1.0) -> float:
    """L2 relative distance, with a scale floor to stay defined at zero."""
    if len(left) != len(right):
        raise ValueError("vectors must have equal length")
    squared = math.fsum(
        (a - b) * (a - b) for a, b in zip(left, right)
    )
    denominator = max(norm(right), abs(reference_scale), 1e-12)
    return math.sqrt(squared) / denominator


def dot(left: Sequence[float], right: Sequence[float]) -> float:
    return math.fsum(a * b for a, b in zip(left, right))
