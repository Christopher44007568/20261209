"""A dependency-free MLP with explicit forward and backward passes.

Losses and gradients use sum semantics over the supplied samples.  This is the
key numerical contract that makes segmented updates equivalent to a full-batch
update: segments return unnormalized sums and are divided by the total sample
count only once, immediately before the optimizer step.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Sequence

Vector = list[float]
Matrix = list[list[float]]


@dataclass
class Params:
    W1: Matrix
    b1: Vector
    W2: Matrix
    b2: Vector

    def clone(self) -> "Params":
        return Params(
            W1=[row[:] for row in self.W1],
            b1=self.b1[:],
            W2=[row[:] for row in self.W2],
            b2=self.b2[:],
        )

    @classmethod
    def zeros_like(cls, other: "Params") -> "Params":
        return cls(
            W1=[[0.0] * len(row) for row in other.W1],
            b1=[0.0] * len(other.b1),
            W2=[[0.0] * len(row) for row in other.W2],
            b2=[0.0] * len(other.b2),
        )

    def add_(self, other: "Params") -> None:
        for dst, src in ((self.W1, other.W1), (self.W2, other.W2)):
            for dst_row, src_row in zip(dst, src):
                for i, value in enumerate(src_row):
                    dst_row[i] += value
        for dst, src in ((self.b1, other.b1), (self.b2, other.b2)):
            for i, value in enumerate(src):
                dst[i] += value

    def scale_(self, factor: float) -> None:
        for matrix in (self.W1, self.W2):
            for row in matrix:
                for i in range(len(row)):
                    row[i] *= factor
        for vector in (self.b1, self.b2):
            for i in range(len(vector)):
                vector[i] *= factor


class MLP:
    """One-hidden-layer tanh MLP with mean-free (sum) loss and gradients."""

    def __init__(self, sizes: Sequence[int], seed: int = 0):
        if len(sizes) != 3:
            raise ValueError("sizes must be (input_dim, hidden_dim, output_dim)")
        n_in, n_hidden, n_out = (int(size) for size in sizes)
        if min(n_in, n_hidden, n_out) <= 0:
            raise ValueError("all layer sizes must be positive")
        rng = random.Random(seed)
        self.params = Params(
            W1=[
                [rng.gauss(0.0, 1.0 / math.sqrt(n_in)) for _ in range(n_in)]
                for _ in range(n_hidden)
            ],
            b1=[0.0] * n_hidden,
            W2=[
                [rng.gauss(0.0, 1.0 / math.sqrt(n_hidden)) for _ in range(n_hidden)]
                for _ in range(n_out)
            ],
            b2=[0.0] * n_out,
        )

    @classmethod
    def from_params(cls, params: Params) -> "MLP":
        model = cls.__new__(cls)
        model.params = params.clone()
        return model

    def clone(self) -> "MLP":
        return MLP.from_params(self.params)

    def zero_grads(self) -> Params:
        return Params.zeros_like(self.params)

    def loss_and_grad_sum(
        self, inputs: Sequence[Sequence[float]], targets: Sequence[Sequence[float]]
    ) -> tuple[float, Params]:
        n_samples = len(inputs)
        if n_samples == 0:
            raise ValueError("cannot compute loss/gradients for an empty batch")
        if len(targets) != n_samples:
            raise ValueError("inputs and targets must contain the same number of samples")

        p = self.params
        n_in = len(p.W1[0])
        n_hidden = len(p.W1)
        n_out = len(p.W2)
        grads = self.zero_grads()
        loss_sum = 0.0

        for x, y in zip(inputs, targets):
            if len(x) != n_in or len(y) != n_out:
                raise ValueError("sample dimension does not match model parameters")

            a1 = [0.0] * n_hidden
            for j in range(n_hidden):
                value = p.b1[j]
                row = p.W1[j]
                for i in range(n_in):
                    value += row[i] * x[i]
                a1[j] = math.tanh(value)

            pred = [0.0] * n_out
            for k in range(n_out):
                value = p.b2[k]
                row = p.W2[k]
                for j in range(n_hidden):
                    value += row[j] * a1[j]
                pred[k] = value

            diff = [pred[k] - y[k] for k in range(n_out)]
            loss_sum += 0.5 * sum(value * value for value in diff)

            g_w2 = grads.W2
            g_b2 = grads.b2
            for k in range(n_out):
                d = diff[k]
                g_b2[k] += d
                row = g_w2[k]
                for j in range(n_hidden):
                    row[j] += d * a1[j]

            g_w1 = grads.W1
            g_b1 = grads.b1
            for j in range(n_hidden):
                slope = 1.0 - a1[j] * a1[j]
                value = 0.0
                for k in range(n_out):
                    value += diff[k] * p.W2[k][j]
                dz1 = value * slope
                g_b1[j] += dz1
                row = g_w1[j]
                for i in range(n_in):
                    row[i] += dz1 * x[i]

        return loss_sum, grads


def make_synthetic_batch(
    n_samples: int,
    input_dim: int,
    output_dim: int,
    seed: int = 1234,
) -> tuple[list[Vector], list[Vector]]:
    """Create one deterministic batch shared by both training modes."""
    if n_samples <= 0 or input_dim <= 0 or output_dim <= 0:
        raise ValueError("batch and feature dimensions must be positive")
    rng = random.Random(seed)
    true_weights = [
        [math.sqrt(3.0 / input_dim) * (rng.random() * 2.0 - 1.0) for _ in range(input_dim)]
        for _ in range(output_dim)
    ]
    inputs: list[Vector] = []
    targets: list[Vector] = []
    for _ in range(n_samples):
        x = [rng.gauss(0.0, 1.0) for _ in range(input_dim)]
        y = [
            sum(weight * value for weight, value in zip(row, x)) + rng.gauss(0.0, 0.02)
            for row in true_weights
        ]
        inputs.append(x)
        targets.append(y)
    return inputs, targets


def parameter_max_abs_diff(left: Params, right: Params) -> float:
    """Maximum elementwise absolute parameter difference."""
    largest = 0.0
    for left_matrix, right_matrix in ((left.W1, right.W1), (left.W2, right.W2)):
        for left_row, right_row in zip(left_matrix, right_matrix):
            for a, b in zip(left_row, right_row):
                largest = max(largest, abs(a - b))
    for left_vector, right_vector in ((left.b1, right.b1), (left.b2, right.b2)):
        for a, b in zip(left_vector, right_vector):
            largest = max(largest, abs(a - b))
    return largest
