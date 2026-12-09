"""Shared deterministic test helpers."""

from __future__ import annotations

from actrecompute.config import ModelConfig, TrainConfig
from actrecompute.planning import SELECTIVE, SAVE_ALL, UNIFORM
from actrecompute.trainer import RecomputeTrainer


def small_model(**overrides) -> ModelConfig:
    values = dict(batch_size=16, width=8, layers=12, dtype_bytes=4, seed=101)
    values.update(overrides)
    return ModelConfig(**values)


def make_trainer(
    mode: str = SELECTIVE,
    *,
    model: ModelConfig | None = None,
    window: int = 3,
    save_budget: int = 3,
    learning_rate: float = 1.0e-3,
) -> RecomputeTrainer:
    model_config = model or small_model()
    config = TrainConfig(
        model=model_config,
        mode=mode,
        window=window,
        save_budget=save_budget,
        learning_rate=learning_rate,
    )
    return RecomputeTrainer(config)


def assert_parameters_equal(first: RecomputeTrainer, second: RecomputeTrainer) -> None:
    assert first.step == second.step
    for left_layer, right_layer in zip(first.model.layers, second.model.layers):
        assert left_layer.bias == right_layer.bias
        for left_row, right_row in zip(left_layer.weight, right_layer.weight):
            assert left_row == right_row


def parameter_max_abs_diff(first: RecomputeTrainer, second: RecomputeTrainer) -> float:
    maximum = 0.0
    for left_layer, right_layer in zip(first.model.layers, second.model.layers):
        maximum = max(
            maximum,
            max(abs(a - b) for a, b in zip(left_layer.bias, right_layer.bias)),
        )
        for left_row, right_row in zip(left_layer.weight, right_layer.weight):
            maximum = max(maximum, max(abs(a - b) for a, b in zip(left_row, right_row)))
    return maximum


MODES = (SAVE_ALL, UNIFORM, SELECTIVE)
