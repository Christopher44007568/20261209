"""Minimal FP64 optimizer with serializable snapshots.

The reference trainer keeps master parameters and optimizer state in IEEE
double precision (the same convention as real mixed-precision training with
FP32/FP64 master weights).  This makes the high-precision oracle a strict
numerical reference and keeps optimizer snapshots deterministic across node
counts.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence


class SGD:
    """Plain SGD with optional momentum (Nesterov disabled for clarity)."""

    kind = "sgd"

    def __init__(self, params: Sequence[float], lr: float = 0.01,
                 momentum: float = 0.0) -> None:
        self.params: list[float] = [float(x) for x in params]
        self.lr = float(lr)
        self.momentum = float(momentum)
        self.velocity: list[float] = [0.0] * len(self.params)
        self.step_count = 0

    def step(self, gradients: Sequence[float]) -> None:
        if len(gradients) != len(self.params):
            raise ValueError("gradient length does not match parameters")
        if self.momentum > 0.0:
            beta = self.momentum
            for i, gradient in enumerate(gradients):
                velocity = beta * self.velocity[i] + float(gradient)
                self.velocity[i] = velocity
                self.params[i] -= self.lr * velocity
        else:
            for i, gradient in enumerate(gradients):
                self.params[i] -= self.lr * float(gradient)
        self.step_count += 1

    def zero_grad(self) -> None:
        # The simulation passes fresh gradients each round; this exists for
        # API completeness with real training loops.
        return None

    def state_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "lr": self.lr,
            "momentum": self.momentum,
            "step_count": self.step_count,
            "params": list(self.params),
            "velocity": list(self.velocity),
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        self.lr = float(state["lr"])
        self.momentum = float(state["momentum"])
        self.step_count = int(state["step_count"])
        self.params = [float(x) for x in state["params"]]
        velocity = [float(x) for x in state["velocity"]]
        if len(velocity) != len(self.params):
            raise ValueError("optimizer velocity length mismatch")
        self.velocity = velocity

    def clone(self) -> "SGD":
        copy = SGD(self.params, lr=self.lr, momentum=self.momentum)
        copy.load_state_dict(self.state_dict())
        return copy
