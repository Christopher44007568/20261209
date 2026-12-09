"""Reproducible optimization workloads used by tests and benchmarks.

Two workloads are provided:

* :func:`fixed_delta_workload` -- each worker emits a predetermined additive
  delta, so the exact final parameter vector is known analytically and the
  asynchronous service must match the synchronous reference to machine
  precision (order-independent additions).
* :class:`QuadraticWorkload` -- a strongly convex quadratic
  ``f(w) = 0.5 * ||A w - b||^2`` with gradient-descent deltas.  Both sync
  and bounded-staleness runs converge to the same fixed point, allowing a
  ``1e-4`` relative-deviation check at staleness 0/2/4.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

from .vectors import Vector, dot, vector


SequenceLike = list[float] | Vector


@dataclass
class QuadraticWorkload:
    """Deterministic least-squares quadratic with an L2 regularizer."""

    a_matrix: list[list[float]]
    targets: list[float]
    learning_rate: float = 0.05
    l2: float = 1e-6

    @classmethod
    def create(
        cls,
        dim: int,
        samples: int,
        seed: int = 20261209,
        learning_rate: float = 0.05,
        l2: float = 1e-6,
    ) -> "QuadraticWorkload":
        rng = random.Random(seed)
        a_matrix = [
            [rng.uniform(-1.0, 1.0) for _ in range(dim)]
            for _ in range(samples)
        ]
        true_weights = [rng.uniform(-2.0, 2.0) for _ in range(dim)]
        # Add a constant offset so the optimum is never the zero vector.
        targets = [
            dot(row, true_weights) + 0.75 for row in a_matrix
        ]
        return cls(a_matrix, targets, learning_rate, l2)

    @property
    def dim(self) -> int:
        return len(self.a_matrix[0])

    def gradient(self, params: SequenceLike, row_index: int) -> Vector:
        row = self.a_matrix[row_index]
        residual = dot(row, params) - self.targets[row_index]
        return vector(
            (residual * value + self.l2 * params[j])
            for j, value in enumerate(row)
        )

    def delta(self, params: SequenceLike, row_index: int) -> Vector:
        grad = self.gradient(params, row_index)
        for index in range(len(grad)):
            grad[index] = -self.learning_rate * grad[index]
        return grad

    def loss(self, params: SequenceLike) -> float:
        total = 0.0
        for row, target in zip(self.a_matrix, self.targets):
            residual = dot(row, params) - target
            total += residual * residual
        reg = self.l2 * dot(params, params)
        return 0.5 * total + 0.5 * reg

    def sample_count(self) -> int:
        return len(self.a_matrix)


@dataclass
class FullBatchQuadratic:
    """Deterministic full-batch quadratic for reproducible convergence.

    Every worker computes the same full-dataset gradient, so there is no
    sampling noise and every bounded-staleness run converges to the same
    fixed point as the synchronous reference.  Rows are scaled to unit-ish
    variance for a well-conditioned problem and stable gradient descent.
    """

    a_matrix: list[list[float]]
    targets: list[float]
    learning_rate: float = 0.1
    l2: float = 1e-3

    @classmethod
    def create(
        cls,
        dim: int,
        samples: int,
        seed: int = 99,
        learning_rate: float = 0.1,
        l2: float = 1e-3,
    ) -> "FullBatchQuadratic":
        rng = random.Random(seed)
        a_matrix = [
            [rng.uniform(-1.0, 1.0) for _ in range(dim)]
            for _ in range(samples)
        ]
        true_weights = [rng.uniform(-2.0, 2.0) for _ in range(dim)]
        targets = [dot(row, true_weights) + 0.75 for row in a_matrix]
        scale = math.sqrt(samples)
        a_matrix = [[value / scale for value in row] for row in a_matrix]
        targets = [value / scale for value in targets]
        return cls(a_matrix, targets, learning_rate, l2)

    @property
    def dim(self) -> int:
        return len(self.a_matrix[0])

    def sample_count(self) -> int:
        return len(self.a_matrix)

    def full_gradient(self, params: SequenceLike) -> Vector:
        grad = vector(size=len(params))
        for row, target in zip(self.a_matrix, self.targets):
            residual = dot(row, params) - target
            for index, value in enumerate(row):
                grad[index] += residual * value
        for index in range(len(grad)):
            grad[index] += self.l2 * params[index]
        return grad

    def delta(
        self, worker_id: int, update_index: int, params: SequenceLike
    ) -> Vector:
        grad = self.full_gradient(params)
        for index in range(len(grad)):
            grad[index] *= -self.learning_rate
        return grad

    def loss(self, params: SequenceLike) -> float:
        total = 0.0
        for row, target in zip(self.a_matrix, self.targets):
            residual = dot(row, params) - target
            total += residual * residual
        return 0.5 * total + 0.5 * self.l2 * dot(params, params)


@dataclass
class FixedDeltaWorkload:
    """Analytically checkable additive-delta workload."""

    deltas: list[Vector]

    @classmethod
    def create(
        cls, dim: int, workers: int, updates_per_worker: int,
        seed: int = 424242,
    ) -> "FixedDeltaWorkload":
        rng = random.Random(seed)
        deltas = [
            vector(rng.uniform(-0.1, 0.1) for _ in range(dim))
            for _ in range(workers * updates_per_worker)
        ]
        return cls(deltas)

    def expected_sum(self) -> Vector:
        total = vector(size=len(self.deltas[0]))
        for delta in self.deltas:
            for index, value in enumerate(delta):
                total[index] += value
        return total


def fixed_delta_workload(
    dim: int, workers: int, updates_per_worker: int, seed: int = 424242
) -> FixedDeltaWorkload:
    return FixedDeltaWorkload.create(
        dim, workers, updates_per_worker, seed
    )
