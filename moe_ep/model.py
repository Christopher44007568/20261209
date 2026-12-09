"""Model parameters and deterministic float64 math primitives.

All heavy math is plain numpy float64 GEMMs with a fixed shape per
call site, so results are bit-identical for identical inputs on every
rank and for every worker count.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from .data import _generator

F64 = np.float64


# ------------------------------------------------------------------ math
def softmax(x: NDArray, axis: int = -1) -> NDArray:
    x = x - x.max(axis=axis, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=axis, keepdims=True)


def gelu(x: NDArray) -> NDArray:
    t = _torch()
    return t.nn.functional.gelu(
        torch_from(x), approximate="none").numpy()


def gelu_grad(x: NDArray) -> NDArray:
    torch = _torch()
    t = torch_from(x)
    z = t / np.sqrt(2.0)
    out = (0.5 * (1.0 + torch.erf(z))
           + t * torch.exp(-z * z) / np.sqrt(2.0 * np.pi))
    return out.numpy()


def _torch():
    import torch

    torch.set_num_threads(1)
    return torch


def torch_from(x: NDArray):
    return _torch().from_numpy(np.ascontiguousarray(x))


def cross_entropy_per_token(logits: NDArray, targets: NDArray) -> NDArray:
    """Per-token CE loss, float64. logits: (n, vocab)."""
    p = softmax(logits, axis=1)
    n = logits.shape[0]
    return -np.log(p[np.arange(n), targets])


# ------------------------------------------------------------------ params
class Params:
    """Flat container of float64 parameter arrays.

    Shared/router/head params live on every rank (updated identically).
    Expert params live only on their owner rank; ``experts[e]`` is None
    for experts this rank does not own.
    """

    def __init__(self, cfg, rank: int = 0, world: int = 1):
        self.cfg = cfg
        gen = _generator(cfg.seed, 7_919)

        def randn(*shape: int) -> NDArray:
            scale = 1.0 / np.sqrt(shape[0] if shape else 1)
            return gen.standard_normal(shape, dtype=F64) * scale

        self.Wr = randn(cfg.d_model, cfg.n_experts)
        self.br = np.zeros(cfg.n_experts, dtype=F64)
        self.Wh = randn(cfg.d_model, cfg.vocab)
        self.bh = np.zeros(cfg.vocab, dtype=F64)

        epw = cfg.experts_per_worker if world > 1 else cfg.n_experts
        first = rank * epw if world > 1 else 0
        self.local_experts = list(range(first, first + epw))
        self.experts: list[dict | None] = [None] * cfg.n_experts
        for e in range(cfg.n_experts):
            # Draw from the same stream so every rank could reproduce any
            # expert; only owners keep the arrays.
            w1 = randn(cfg.d_model, cfg.d_hidden)
            b1 = np.zeros(cfg.d_hidden, dtype=F64)
            w2 = randn(cfg.d_hidden, cfg.d_model)
            b2 = np.zeros(cfg.d_model, dtype=F64)
            if e in self.local_experts:
                self.experts[e] = {"W1": w1, "b1": b1, "W2": w2, "b2": b2}

    # -- gradient buffer --------------------------------------------
    def zero_grads(self) -> dict:
        cfg = self.cfg
        grads = {
            "Wr": np.zeros_like(self.Wr),
            "br": np.zeros_like(self.br),
            "Wh": np.zeros_like(self.Wh),
            "bh": np.zeros_like(self.bh),
            "experts": {},
        }
        for e in self.local_experts:
            grads["experts"][e] = {
                "W1": np.zeros((cfg.d_model, cfg.d_hidden), F64),
                "b1": np.zeros(cfg.d_hidden, F64),
                "W2": np.zeros((cfg.d_hidden, cfg.d_model), F64),
                "b2": np.zeros(cfg.d_model, F64),
            }
        return grads

    def apply_grads(self, grads: dict, lr: float) -> None:
        self.Wr -= lr * grads["Wr"]
        self.br -= lr * grads["br"]
        self.Wh -= lr * grads["Wh"]
        self.bh -= lr * grads["bh"]
        for e in self.local_experts:
            for k in ("W1", "b1", "W2", "b2"):
                self.experts[e][k] -= lr * grads["experts"][e][k]

    # -- (de)serialisation for comparisons --------------------------
    def shared_state(self) -> dict:
        return {"Wr": self.Wr, "br": self.br, "Wh": self.Wh, "bh": self.bh}

    def expert_state(self, e: int) -> dict:
        assert self.experts[e] is not None
        return self.experts[e]
