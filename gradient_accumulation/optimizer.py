"""Minimal SGD optimizer that applies exactly one update per step call."""

from __future__ import annotations

from .model import Params


class SGD:
    def __init__(self, params: Params, lr: float = 0.01):
        if lr <= 0.0:
            raise ValueError("lr must be positive")
        self.params = params
        self.lr = float(lr)
        self.steps = 0

    def step(self, grads: Params) -> None:
        """Apply ``params -= lr * grads`` exactly once."""
        lr = self.lr
        for params_matrix, grads_matrix in (
            (self.params.W1, grads.W1),
            (self.params.W2, grads.W2),
        ):
            for params_row, grads_row in zip(params_matrix, grads_matrix):
                for i, grad in enumerate(grads_row):
                    params_row[i] -= lr * grad
        for params_vector, grads_vector in (
            (self.params.b1, grads.b1),
            (self.params.b2, grads.b2),
        ):
            for i, grad in enumerate(grads_vector):
                params_vector[i] -= lr * grad
        self.steps += 1
