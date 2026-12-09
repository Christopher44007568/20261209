"""Unified learning-rate and weight-decay milestone schedule."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence, Tuple


def _normalize_milestones(values: Sequence[int], name: str) -> Tuple[int, ...]:
    milestones = tuple(int(value) for value in values)
    if any(value < 1 for value in milestones):
        raise ValueError(f"{name} milestones are 1-based update numbers and must be >= 1")
    if len(set(milestones)) != len(milestones):
        raise ValueError(f"{name} milestones must be unique")
    return tuple(sorted(milestones))


@dataclass(frozen=True)
class ScheduleConfig:
    """Deterministic hyperparameter schedule.

    Milestones are 1-based optimizer-update numbers.  A milestone at ``m`` is
    applied to update number ``m`` itself, so the trigger point is unambiguous
    for both the single-machine reference and every worker topology.
    """

    initial_lr: float = 0.05
    lr_milestones: Sequence[int] = field(default_factory=lambda: (6, 12, 18))
    lr_decay_factor: float = 0.1
    lr_min: float = 0.0
    initial_weight_decay: float = 0.01
    wd_milestones: Sequence[int] = field(default_factory=tuple)
    wd_decay_factor: float = 1.0
    wd_min: float = 0.0

    def __post_init__(self) -> None:
        if self.initial_lr < 0.0:
            raise ValueError("initial_lr must be >= 0")
        if self.initial_weight_decay < 0.0:
            raise ValueError("initial_weight_decay must be >= 0")
        if not 0.0 <= self.lr_decay_factor <= 1.0:
            raise ValueError("lr_decay_factor must be in [0, 1]")
        if not 0.0 <= self.wd_decay_factor <= 1.0:
            raise ValueError("wd_decay_factor must be in [0, 1]")
        if self.lr_min < 0.0 or self.wd_min < 0.0:
            raise ValueError("minimum schedule values must be >= 0")

        object.__setattr__(
            self, "lr_milestones", _normalize_milestones(self.lr_milestones, "lr")
        )
        object.__setattr__(
            self, "wd_milestones", _normalize_milestones(self.wd_milestones, "wd")
        )

    def lr_at_update(self, update_number: int) -> float:
        triggers = sum(milestone <= update_number for milestone in self.lr_milestones)
        value = self.initial_lr * (self.lr_decay_factor ** triggers)
        return max(self.lr_min, value)

    def weight_decay_at_update(self, update_number: int) -> float:
        triggers = sum(milestone <= update_number for milestone in self.wd_milestones)
        value = self.initial_weight_decay * (self.wd_decay_factor ** triggers)
        return max(self.wd_min, value)
