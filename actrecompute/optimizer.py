"""Adam optimizer with serializable moments and in-place updates."""

from __future__ import annotations

from typing import Any

from .config import TrainConfig
from .model import DeterministicMLP, Gradients
from .tensorops import Matrix, Vector, vector_zeros, zeros


class Adam:
    def __init__(self, config: TrainConfig, model: DeterministicMLP) -> None:
        self.config = config
        self.model = model
        self.step_count = 0
        self.momentum: list[list[Matrix | Vector]] = []
        self.variance: list[list[Matrix | Vector]] = []
        width = model.config.width
        for _ in model.layers:
            self.momentum.append([zeros(width, width), vector_zeros(width)])
            self.variance.append([zeros(width, width), vector_zeros(width)])

    def state_shapes(self) -> list[tuple[int, ...]]:
        width = self.model.config.width
        shapes: list[tuple[int, ...]] = []
        for _ in self.model.layers:
            shapes.extend(((width, width), (width,)))
            shapes.extend(((width, width), (width,)))
        return shapes

    def step(self, gradients: Gradients) -> None:
        cfg = self.config
        self.step_count += 1
        beta1 = cfg.adam_beta1
        beta2 = cfg.adam_beta2
        eps = cfg.adam_epsilon
        bias_correction1 = 1.0 - beta1 ** self.step_count
        bias_correction2 = 1.0 - beta2 ** self.step_count

        for layer_index, layer in enumerate(self.model.layers):
            weight_grad, bias_grad = gradients[layer_index]
            weight_m, bias_m = self.momentum[layer_index]
            weight_v, bias_v = self.variance[layer_index]

            for i, row in enumerate(layer.weight):
                m_row = weight_m[i]
                v_row = weight_v[i]
                g_row = weight_grad[i]
                for j in range(len(row)):
                    gradient = g_row[j]
                    m = beta1 * m_row[j] + (1.0 - beta1) * gradient
                    v = beta2 * v_row[j] + (1.0 - beta2) * gradient * gradient
                    m_row[j] = m
                    v_row[j] = v
                    m_hat = m / bias_correction1
                    v_hat = v / bias_correction2
                    row[j] -= cfg.learning_rate * m_hat / (v_hat ** 0.5 + eps)

            for j, gradient in enumerate(bias_grad):
                m = beta1 * bias_m[j] + (1.0 - beta1) * gradient
                v = beta2 * bias_v[j] + (1.0 - beta2) * gradient * gradient
                bias_m[j] = m
                bias_v[j] = v
                m_hat = m / bias_correction1
                v_hat = v / bias_correction2
                layer.bias[j] -= cfg.learning_rate * m_hat / (v_hat ** 0.5 + eps)

    def state_dict(self) -> dict[str, Any]:
        return {
            "name": "adam",
            "step": self.step_count,
            "beta1": self.config.adam_beta1,
            "beta2": self.config.adam_beta2,
            "epsilon": self.config.adam_epsilon,
            "momentum": [
                {"weight": [row[:] for row in m[0]], "bias": list(m[1])}
                for m in self.momentum
            ],
            "variance": [
                {"weight": [row[:] for row in v[0]], "bias": list(v[1])}
                for v in self.variance
            ],
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if state.get("name") != "adam":
            raise ValueError("unsupported optimizer state")
        self.step_count = int(state["step"])
        momentum = state["momentum"]
        variance = state["variance"]
        if len(momentum) != len(self.momentum) or len(variance) != len(self.variance):
            raise ValueError("optimizer state layer count mismatch")
        for index, saved in enumerate(momentum):
            self.momentum[index][0] = [row[:] for row in saved["weight"]]
            self.momentum[index][1] = list(saved["bias"])
        for index, saved in enumerate(variance):
            self.variance[index][0] = [row[:] for row in saved["weight"]]
            self.variance[index][1] = list(saved["bias"])
