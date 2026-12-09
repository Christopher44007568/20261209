"""Small deterministic vector helpers used by the zero-dependency reference."""

from __future__ import annotations

from typing import Sequence


def add_into(destination: list[float], source: Sequence[float]) -> None:
    if len(destination) != len(source):
        raise ValueError("vector lengths do not match")
    for index, value in enumerate(source):
        destination[index] += value


def scaled(values: Sequence[float], factor: float) -> list[float]:
    return [float(value) * float(factor) for value in values]


def relative_l2_error(actual: Sequence[float], expected: Sequence[float]) -> float:
    if len(actual) != len(expected):
        raise ValueError("vector lengths do not match")
    error_sq = 0.0
    expected_sq = 0.0
    for left, right in zip(actual, expected):
        delta = float(left) - float(right)
        error_sq += delta * delta
        expected_sq += float(right) * float(right)
    denominator = expected_sq ** 0.5
    if denominator <= 1e-300:
        return (error_sq ** 0.5)
    return (error_sq ** 0.5) / denominator
