"""Same-batch comparison of full-batch updates and segmented updates."""

from __future__ import annotations

import statistics
import time
from dataclasses import dataclass

from .accumulator import GradientAccumulator
from .model import (
    MLP,
    Params,
    make_synthetic_batch,
    parameter_max_abs_diff,
)
from .optimizer import SGD


@dataclass(frozen=True)
class BenchmarkConfig:
    batch_size: int = 1024
    input_dim: int = 16
    hidden_dim: int = 32
    output_dim: int = 4
    steps: int = 6
    repetitions: int = 5
    warmup: int = 1
    num_segments: int = 4
    lr: float = 0.01
    model_seed: int = 7
    data_seed: int = 1234
    max_param_deviation: float = 1e-5
    min_throughput_ratio: float = 0.80

    def validate(self) -> None:
        if min(self.batch_size, self.steps, self.repetitions) <= 0:
            raise ValueError("batch_size, steps and repetitions must be positive")
        if self.warmup < 0:
            raise ValueError("warmup cannot be negative")
        if self.max_param_deviation < 0.0:
            raise ValueError("max_param_deviation cannot be negative")
        if not 0.0 <= self.min_throughput_ratio <= 1.0:
            raise ValueError("min_throughput_ratio must be in [0, 1]")


@dataclass(frozen=True)
class ExperimentReport:
    config: BenchmarkConfig
    parameter_max_abs_error: float
    full_batch_throughput: float
    accumulated_throughput: float
    throughput_ratio: float
    full_batch_loss: float
    accumulated_loss: float

    @property
    def correctness_ok(self) -> bool:
        return self.parameter_max_abs_error <= self.config.max_param_deviation

    @property
    def throughput_ok(self) -> bool:
        return self.throughput_ratio >= self.config.min_throughput_ratio

    @property
    def passed(self) -> bool:
        # Correctness and throughput are independent gates.  A fast run cannot
        # compensate for parameter drift.
        return self.correctness_ok and self.throughput_ok


def _train_sequence(
    mode: str,
    initial: Params,
    inputs: list[list[float]],
    targets: list[list[float]],
    steps: int,
    num_segments: int,
    lr: float,
) -> tuple[Params, float]:
    model = MLP.from_params(initial)
    optimizer = SGD(model.params, lr=lr)
    if mode == "full":
        for _ in range(steps):
            loss_sum, grads = model.loss_and_grad_sum(inputs, targets)
            grads.scale_(1.0 / len(inputs))
            optimizer.step(grads)
            last_loss = loss_sum / len(inputs)
    elif mode == "accumulated":
        accumulator = GradientAccumulator(
            model=model,
            optimizer=optimizer,
            num_segments=num_segments,
        )
        for _ in range(steps):
            accumulator.accumulate_batch(inputs, targets)
            last_loss = accumulator.step()
    else:
        raise ValueError(f"unknown training mode: {mode}")
    return model.params, last_loss


def run_experiment(config: BenchmarkConfig | None = None) -> ExperimentReport:
    """Compare both modes on identical parameters, batch, order, and optimizer.

    Correctness is measured from final parameters after the same number of
    update steps.  Throughput is measured on fresh, identical sequences using
    alternating mode order to reduce frequency/order bias.
    """
    config = config or BenchmarkConfig()
    config.validate()
    inputs, targets = make_synthetic_batch(
        config.batch_size,
        config.input_dim,
        config.output_dim,
        seed=config.data_seed,
    )
    initial_model = MLP(
        (config.input_dim, config.hidden_dim, config.output_dim),
        seed=config.model_seed,
    )
    initial = initial_model.params.clone()

    full_params, full_loss = _train_sequence(
        "full",
        initial,
        inputs,
        targets,
        config.steps,
        config.num_segments,
        config.lr,
    )
    accumulated_params, accumulated_loss = _train_sequence(
        "accumulated",
        initial,
        inputs,
        targets,
        config.steps,
        config.num_segments,
        config.lr,
    )
    max_abs_error = parameter_max_abs_diff(full_params, accumulated_params)

    for mode in ("full", "accumulated"):
        for _ in range(config.warmup):
            _train_sequence(
                mode,
                initial,
                inputs,
                targets,
                config.steps,
                config.num_segments,
                config.lr,
            )

    full_seconds: list[float] = []
    accumulated_seconds: list[float] = []
    for index in range(config.repetitions):
        order = ("full", "accumulated") if index % 2 == 0 else ("accumulated", "full")
        for mode in order:
            started = time.perf_counter()
            _train_sequence(
                mode,
                initial,
                inputs,
                targets,
                config.steps,
                config.num_segments,
                config.lr,
            )
            elapsed = time.perf_counter() - started
            if mode == "full":
                full_seconds.append(elapsed)
            else:
                accumulated_seconds.append(elapsed)

    samples = config.batch_size * config.steps
    full_time = statistics.median(full_seconds)
    accumulated_time = statistics.median(accumulated_seconds)
    full_throughput = samples / full_time
    accumulated_throughput = samples / accumulated_time
    throughput_ratio = accumulated_throughput / full_throughput

    return ExperimentReport(
        config=config,
        parameter_max_abs_error=max_abs_error,
        full_batch_throughput=full_throughput,
        accumulated_throughput=accumulated_throughput,
        throughput_ratio=throughput_ratio,
        full_batch_loss=full_loss,
        accumulated_loss=accumulated_loss,
    )
