"""Configuration objects for the activation-recomputation runtime."""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any

from .errors import ConfigurationError
from .planning import SELECTIVE, MODES


@dataclass(frozen=True)
class ModelConfig:
    batch_size: int = 128
    width: int = 32
    layers: int = 24
    dtype_bytes: int = 4
    seed: int = 20261209

    def validate(self) -> None:
        if self.batch_size <= 0:
            raise ConfigurationError("batch_size must be positive")
        if self.width <= 0:
            raise ConfigurationError("width must be positive")
        if self.layers <= 0:
            raise ConfigurationError("layers must be positive")
        if self.dtype_bytes <= 0:
            raise ConfigurationError("dtype_bytes must be positive")

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "ModelConfig":
        allowed = {field for field in cls.__dataclass_fields__}
        unknown = set(value) - allowed
        if unknown:
            raise ConfigurationError(f"unknown model configuration fields: {sorted(unknown)}")
        config = cls(**value)
        config.validate()
        return config


@dataclass(frozen=True)
class TrainConfig:
    model: ModelConfig
    mode: str = SELECTIVE
    window: int = 4
    save_budget: int = 4
    learning_rate: float = 1.0e-3
    adam_beta1: float = 0.9
    adam_beta2: float = 0.999
    adam_epsilon: float = 1.0e-8

    def validate(self) -> None:
        self.model.validate()
        if self.mode not in MODES:
            raise ConfigurationError(f"mode must be one of {MODES}")
        if self.window <= 0:
            raise ConfigurationError("window must be positive")
        if self.save_budget < 0:
            raise ConfigurationError("save_budget must be non-negative")
        if self.learning_rate <= 0:
            raise ConfigurationError("learning_rate must be positive")
        if not 0.0 <= self.adam_beta1 < 1.0 or not 0.0 <= self.adam_beta2 < 1.0:
            raise ConfigurationError("Adam betas must lie in [0, 1)")
        if self.adam_epsilon <= 0:
            raise ConfigurationError("Adam epsilon must be positive")

    def as_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["model"] = self.model.as_dict()
        return data

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "TrainConfig":
        model = ModelConfig.from_dict(value["model"])
        fields = {field for field in cls.__dataclass_fields__ if field != "model"}
        kwargs = {key: item for key, item in value.items() if key in fields}
        config = cls(model=model, **kwargs)
        config.validate()
        return config
