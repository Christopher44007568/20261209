"""Deterministic agreement metrics over probability vectors."""

from __future__ import annotations

import math
from collections.abc import Sequence

from .model import ConsistencyStatus


def mean_probabilities(
    probabilities: Sequence[tuple[float, ...]],
    label_count: int,
) -> tuple[float, ...]:
    """Average vectors using an order-independent, compensated summation."""

    count = len(probabilities)
    if count == 0:
        return tuple(0.0 for _ in range(label_count))
    return tuple(
        math.fsum(vector[index] for vector in probabilities) / count
        for index in range(label_count)
    )


def mean_total_variation(
    probabilities: Sequence[tuple[float, ...]],
    mean: tuple[float, ...],
) -> float:
    """Average total-variation distance from the ensemble mean."""

    count = len(probabilities)
    if count == 0:
        return 0.0
    distances = []
    for vector in probabilities:
        distances.append(
            0.5
            * math.fsum(
                abs(value - mean[index])
                for index, value in enumerate(vector)
            )
        )
    return math.fsum(distances) / count


def normalized_js_divergence(
    probabilities: Sequence[tuple[float, ...]],
    mean: tuple[float, ...],
) -> float:
    """Generalized Jensen-Shannon divergence, normalized to ``[0, 1]``.

    ``JSD(P_1..P_n) = H(mean(P_i)) - mean(H(P_i))``.  Dividing by
    ``log(label_count)`` makes the value independent of the label count.
    """

    count = len(probabilities)
    if count == 0:
        return 0.0
    label_count = len(mean)
    if label_count < 2:
        return 0.0

    mean_entropy = _entropy(mean)
    member_entropy = math.fsum(_entropy(vector) for vector in probabilities) / count
    divergence = max(0.0, mean_entropy - member_entropy)
    normalizer = math.log(label_count)
    value = divergence / normalizer
    return min(1.0, max(0.0, value))


def consistency_status(
    probability_count: int,
    total_variation: float | None,
    threshold: float,
) -> ConsistencyStatus:
    """Classify consistency without relying on arrival order or timing."""

    if probability_count < 2 or total_variation is None:
        return ConsistencyStatus.INSUFFICIENT
    if total_variation <= 1e-12:
        return ConsistencyStatus.UNANIMOUS
    if 1.0 - total_variation >= threshold:
        return ConsistencyStatus.CONSISTENT
    return ConsistencyStatus.DIVERGENT


def _entropy(vector: tuple[float, ...]) -> float:
    return -math.fsum(
        value * math.log(value) for value in vector if value > 0.0
    )
