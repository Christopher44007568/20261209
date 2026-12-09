"""Configuration for the compact multi-adapter LoRA reference tool."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class LoraConfig:
    """Shape and scaling contract used by the synthetic transformer bank."""

    hidden: int = 128
    intermediate: int = 448
    n_blocks: int = 2
    vocab: int = 25
    rank: int = 4
    alpha: float = 4.0
    seed: int = 20261209

    @property
    def scale(self) -> float:
        return self.alpha / self.rank

    def validate(self) -> None:
        positive = {
            "hidden": self.hidden,
            "intermediate": self.intermediate,
            "n_blocks": self.n_blocks,
            "vocab": self.vocab,
            "rank": self.rank,
        }
        for name, value in positive.items():
            if not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if self.alpha <= 0:
            raise ValueError("alpha must be positive")
