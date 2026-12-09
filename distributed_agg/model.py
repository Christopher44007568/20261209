"""A small numpy MLP (one hidden layer, tanh) with MSE loss.

All loss/gradient entry points use *sum* semantics over the shard:
they return the sum of per-sample losses and the gradient of that
sum.  The aggregation layer divides by the global sample count, which
keeps uneven shards mathematically exact.
"""

from __future__ import annotations

import numpy as np

PARAM_NAMES = ("W1", "b1", "W2", "b2")


def init_params(n_in: int, n_hidden: int, n_out: int, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    params = {
        "W1": rng.normal(0.0, 1.0 / np.sqrt(n_in), size=(n_in, n_hidden)),
        "b1": np.zeros(n_hidden),
        "W2": rng.normal(0.0, 1.0 / np.sqrt(n_hidden), size=(n_hidden, n_out)),
        "b2": np.zeros(n_out),
    }
    return {k: v.astype(np.float64) for k, v in params.items()}


def forward(params: dict, X: np.ndarray) -> tuple:
    z1 = X @ params["W1"] + params["b1"]
    a1 = np.tanh(z1)
    z2 = a1 @ params["W2"] + params["b2"]
    return z1, a1, z2


def loss_and_grad_sum(params: dict, X: np.ndarray, Y: np.ndarray) -> tuple:
    """Return (sum of per-sample MSE losses, grads of that sum)."""
    n = X.shape[0]
    _, a1, z2 = forward(params, X)
    diff = z2 - Y
    loss_sum = 0.5 * float(np.sum(diff * diff))

    dz2 = diff
    grads = {
        "W2": a1.T @ dz2,
        "b2": dz2.sum(axis=0),
        "W1": X.T @ ((dz2 @ params["W2"].T) * (1.0 - a1 * a1)),
        "b1": ((dz2 @ params["W2"].T) * (1.0 - a1 * a1)).sum(axis=0),
    }
    return loss_sum, grads
