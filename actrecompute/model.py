"""Deterministic tanh MLP and exact segment-wise backward kernels."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Optional, Sequence

from .config import ModelConfig
from .memory import Allocation, MemoryLedger
from .tensorops import (
    Matrix,
    Vector,
    accumulate_bias_gradient,
    accumulate_weight_gradient,
    gradient_norm,
    linear,
    matmul,
    mse_gradient,
    mean_squared_loss,
    random_matrix,
    tanh_backward,
    tanh_matrix,
    transpose,
    vector_zeros,
    zeros,
)


@dataclass
class LayerParams:
    weight: Matrix
    bias: Vector


@dataclass
class LayerCache:
    index: int
    x: Matrix
    pre_activation: Matrix
    pre_activation_alloc: Allocation
    activation: Optional[Matrix]
    activation_alloc: Optional[Allocation]

    def release(self) -> None:
        self.pre_activation_alloc.release()
        if self.activation_alloc is not None:
            self.activation_alloc.release()


Gradients = list[list[Matrix | Vector]]


class DeterministicMLP:
    """A width-constant tanh MLP with L dense layers."""

    def __init__(self, config: ModelConfig) -> None:
        config.validate()
        self.config = config
        rng = random.Random(config.seed)
        scale = math.sqrt(1.0 / config.width)
        self.layers = [
            LayerParams(
                weight=random_matrix(config.width, config.width, rng, scale),
                bias=vector_zeros(config.width),
            )
            for _ in range(config.layers)
        ]

    @property
    def width(self) -> int:
        return self.config.width

    @property
    def layers_count(self) -> int:
        return self.config.layers

    def parameter_shapes(self) -> list[tuple[int, ...]]:
        width = self.config.width
        shapes: list[tuple[int, ...]] = []
        for _ in self.layers:
            shapes.extend(((width, width), (width,)))
        return shapes

    def parameter_bytes(self, dtype_bytes: Optional[int] = None) -> int:
        item_size = self.config.dtype_bytes if dtype_bytes is None else dtype_bytes
        return sum(math.prod(shape) * item_size for shape in self.parameter_shapes())

    def zero_gradients(self) -> Gradients:
        width = self.config.width
        return [[zeros(width, width), vector_zeros(width)] for _ in self.layers]

    def state_dict(self) -> dict[str, list[list[float]] | list[float]]:
        return {
            "layers": [
                {"weight": [row[:] for row in layer.weight], "bias": layer.bias[:]}
                for layer in self.layers
            ]
        }

    def load_state_dict(self, state: dict[str, object]) -> None:
        layers = state["layers"]
        if not isinstance(layers, list) or len(layers) != len(self.layers):
            raise ValueError("model state layer count mismatch")
        width = self.config.width
        for index, (saved, current) in enumerate(zip(layers, self.layers)):
            if not isinstance(saved, dict):
                raise ValueError("invalid saved layer")
            weight = saved["weight"]
            bias = saved["bias"]
            if len(weight) != width or any(len(row) != width for row in weight):
                raise ValueError(f"invalid weight shape at layer {index}")
            if len(bias) != width:
                raise ValueError(f"invalid bias shape at layer {index}")
            current.weight = [row[:] for row in weight]
            current.bias = list(bias)

    def forward_layer(self, index: int, x: Matrix, ledger: MemoryLedger) -> tuple[LayerCache, Matrix]:
        layer = self.layers[index]
        batch = len(x)
        width = self.config.width
        pre_activation = linear(x, layer.weight, layer.bias)
        pre_alloc = ledger.allocate(
            batch, width, role=f"layer-{index}-pre-activation"
        )
        if index < self.layers_count - 1:
            activation = tanh_matrix(pre_activation)
            activation_alloc = ledger.allocate(
                batch, width, role=f"layer-{index}-tanh-output"
            )
            cache = LayerCache(
                index=index,
                x=x,
                pre_activation=pre_activation,
                pre_activation_alloc=pre_alloc,
                activation=activation,
                activation_alloc=activation_alloc,
            )
            return cache, activation
        cache = LayerCache(
            index=index,
            x=x,
            pre_activation=pre_activation,
            pre_activation_alloc=pre_alloc,
            activation=None,
            activation_alloc=None,
        )
        return cache, pre_activation

    def forward_full(self, x: Matrix, ledger: MemoryLedger) -> tuple[Matrix, list[LayerCache]]:
        caches: list[LayerCache] = []
        current = x
        for index in range(self.layers_count):
            cache, current = self.forward_layer(index, current, ledger)
            caches.append(cache)
        return current, caches

    def loss_and_output_gradient(
        self, prediction: Matrix, target: Matrix, ledger: MemoryLedger
    ) -> tuple[float, Matrix, Allocation]:
        loss = mean_squared_loss(prediction, target)
        gradient = mse_gradient(prediction, target)
        alloc = ledger.allocate(
            len(gradient), len(gradient[0]), role="loss-output-gradient"
        )
        return loss, gradient, alloc

    def backward_caches(
        self,
        caches: Sequence[LayerCache],
        gradient_output: Matrix,
        output_allocation: Optional[Allocation],
        gradients: Gradients,
        ledger: MemoryLedger,
        cancel: Optional[callable] = None,
        segment_index: Optional[int] = None,
        cancel_callback: Optional[object] = None,
    ) -> tuple[Optional[Matrix], Optional[Allocation]]:
        d_output = gradient_output
        output_alloc = output_allocation
        d_input: Optional[Matrix] = None
        input_alloc: Optional[Allocation] = None

        for cache in reversed(caches):
            index = cache.index
            if cancel is not None and cancel():
                if cancel_callback is not None:
                    cancel_callback(segment_index, index)
                from .errors import CancellationRequested

                raise CancellationRequested(
                    f"cancelled during backward segment {segment_index} layer {index}"
                )

            if cache.activation is not None:
                d_pre = tanh_backward(cache.activation, d_output)
                d_pre_alloc = ledger.allocate(
                    len(d_pre), len(d_pre[0]), role=f"layer-{index}-tanh-gradient"
                )
            else:
                d_pre = d_output
                d_pre_alloc = None

            accumulate_weight_gradient(cache.x, d_pre, gradients[index][0])  # type: ignore[index]
            accumulate_bias_gradient(d_pre, gradients[index][1])  # type: ignore[index]

            if index > 0:
                d_input = matmul(d_pre, transpose(self.layers[index].weight))
                input_alloc = ledger.allocate(
                    len(d_input), len(d_input[0]), role=f"layer-{index}-input-gradient"
                )
            else:
                d_input = None
                input_alloc = None

            if d_pre_alloc is not None:
                d_pre_alloc.release()
            if output_alloc is not None:
                output_alloc.release()
            cache.release()

            d_output = d_input
            output_alloc = input_alloc

        return d_input, input_alloc

    def gradient_norm(self, gradients: Gradients) -> float:
        return gradient_norm(gradients)
