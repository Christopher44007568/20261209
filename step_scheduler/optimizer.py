"""Optimizer boundary used by the scheduler.

The default reference optimizer is coupled SGD with L2 weight decay:

    p <- p - lr * (average_gradient + weight_decay * p)

It is intentionally deterministic and stateless apart from parameter values,
which makes checkpoint recovery and cross-worker comparison exact.
"""

from __future__ import annotations

from typing import List, Sequence


class SGDWeightDecay:
    def __init__(self, parameters: List[float]) -> None:
        if not isinstance(parameters, list):
            raise TypeError("parameters must be a list[float]")
        self.parameters = parameters

    def step(
        self,
        gradients: Sequence[float],
        lr: float,
        weight_decay: float,
        update_number: int | None = None,
    ) -> None:
        if len(gradients) != len(self.parameters):
            raise ValueError("gradient and parameter lengths do not match")
        lr_value = float(lr)
        decay_value = float(weight_decay)
        for index, parameter in enumerate(self.parameters):
            gradient = float(gradients[index])
            self.parameters[index] = parameter - lr_value * (
                gradient + decay_value * parameter
            )
