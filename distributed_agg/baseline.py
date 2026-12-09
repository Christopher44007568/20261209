"""Single-process full-batch trainer: the correctness/timing baseline."""

from __future__ import annotations

import numpy as np

from . import model


class SingleProcessTrainer:
    def __init__(self, params, X, Y, lr=0.01):
        self.params = {k: np.array(v, dtype=np.float64, copy=True) for k, v in params.items()}
        self.X = X
        self.Y = Y
        self.lr = lr
        self.last_loss_ = None

    def step(self):
        n = self.X.shape[0]
        loss_sum, grad_sums = model.loss_and_grad_sum(self.params, self.X, self.Y)
        self.last_loss_ = loss_sum / n
        for name in self.params:
            self.params[name] -= self.lr * (grad_sums[name] / n)
        return self.last_loss_
