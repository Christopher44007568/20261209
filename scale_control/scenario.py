"""Deterministic stress scenario for the scale-control module.

The scenario is a topology-independent script of canonical global rounds.
Every round has one of five events:

* ``normal``  -- ordinary finite gradient with a wide envelope;
* ``zero``    -- whole-batch zero gradient (all coordinates exactly 0.0);
* ``tiny``    -- extremely small but non-zero update (1e-8..3e-7 envelope);
* ``spike``   -- occasional overflow-inducing magnitude (3..1e4 envelope);
* ``dropout`` -- a node misses the membership barrier (consensus abort).

Gradients are pure functions of ``(round index, coordinate, seed)`` so the
same script produces bit-identical global gradients under 2, 4 and 8 nodes.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Callable, Optional, Sequence

EVENT_NORMAL = "normal"
EVENT_ZERO = "zero"
EVENT_TINY = "tiny"
EVENT_SPIKE = "spike"
EVENT_DROPOUT = "dropout"

STRESS_EVENTS = (EVENT_ZERO, EVENT_TINY, EVENT_SPIKE, EVENT_DROPOUT)


@dataclass(frozen=True)
class RoundSpec:
    index: int
    event: str
    magnitude: float
    seed: int


def default_drop_rounds(length: int) -> tuple[int, ...]:
    """Fixed dropout positions, spread across the script."""
    if length < 8:
        return ()
    return (max(1, length // 12), max(2, length // 4),
            max(3, length * 7 // 12), max(4, length * 15 // 16))


def build_schedule(
    length: int = 160,
    seed: int = 20261209,
    drop_rounds: Optional[Sequence[int]] = None,
    normal_range: tuple[float, float] = (0.3, 1.2),
    tiny_magnitudes: Sequence[float] = (1e-8, 3e-8, 1e-7, 3e-7),
    spike_magnitudes: Sequence[float] = (3.0, 12.0, 80.0, 1e3, 1e4),
) -> list[RoundSpec]:
    """Build the canonical event script.

    Event placement uses stable modular rules plus explicit dropout indices;
    spike and tiny slots are kept apart so tiny rounds are evaluated at a
    recovered scale (the controller recovers in a single clean round).
    """
    rng = random.Random(seed)
    drops = set(default_drop_rounds(length) if drop_rounds is None else drop_rounds)
    specs: list[RoundSpec] = []
    for t in range(length):
        round_seed = seed + t * 7919 + 17
        if t in drops:
            specs.append(RoundSpec(t, EVENT_DROPOUT, 0.0, round_seed))
        elif t % 23 == 5:
            specs.append(RoundSpec(t, EVENT_ZERO, 0.0, round_seed))
        elif t % 19 == 7:
            magnitude = rng.choice(tuple(tiny_magnitudes))
            specs.append(RoundSpec(t, EVENT_TINY, magnitude, round_seed))
        elif t % 17 == 3:
            magnitude = rng.choice(tuple(spike_magnitudes))
            specs.append(RoundSpec(t, EVENT_SPIKE, magnitude, round_seed))
        else:
            specs.append(RoundSpec(t, EVENT_NORMAL,
                                   rng.uniform(normal_range[0], normal_range[1]),
                                   round_seed))
    return specs


def make_direction(dimension: int, seed: int = 101) -> list[float]:
    """Deterministic signed direction vector with healthy component spread."""
    rng = random.Random(seed)
    direction: list[float] = []
    for _ in range(dimension):
        magnitude = rng.uniform(0.25, 1.0)
        sign = 1.0 if rng.random() > 0.3 else -1.0
        direction.append(sign * magnitude)
    return direction


def gradient_for_spec(spec: RoundSpec, dimension: int,
                      direction: Sequence[float]) -> Optional[list[float]]:
    """Materialize the canonical global gradient for one round.

    Returns ``None`` for dropout rounds (no gradient is collected).  Zero
    rounds return an exact all-zero vector.
    """
    if spec.event == EVENT_DROPOUT:
        return None
    if spec.event == EVENT_ZERO or spec.magnitude == 0.0:
        return [0.0] * dimension
    rng = random.Random(spec.seed)
    noise_scale = 0.01 * spec.magnitude
    return [
        spec.magnitude * direction[i] + rng.gauss(0.0, noise_scale)
        for i in range(dimension)
    ]


class ScriptedGradientSource:
    """Gradient source backed by a :class:`~scale_control.scenario.RoundSpec` list."""

    def __init__(self, schedule: Sequence[RoundSpec], dimension: int,
                 direction: Sequence[float] | None = None) -> None:
        self.schedule = list(schedule)
        self.dimension = dimension
        self.direction = list(direction) if direction is not None else make_direction(dimension)

    def __call__(self, round_index: int) -> Optional[list[float]]:
        spec = self.schedule[round_index % len(self.schedule)]
        return gradient_for_spec(spec, self.dimension, self.direction)

    def event_at(self, round_index: int) -> str:
        return self.schedule[round_index % len(self.schedule)].event


class ListGradientSource:
    """Pre-materialized gradients (used by the timing benchmark)."""

    def __init__(self, gradients: Sequence[Optional[list[float]]],
                 events: Sequence[str] | None = None) -> None:
        self.gradients = list(gradients)
        self.events = list(events) if events is not None else [EVENT_NORMAL] * len(gradients)

    def __call__(self, round_index: int) -> Optional[list[float]]:
        return self.gradients[round_index % len(self.gradients)]

    def event_at(self, round_index: int) -> str:
        return self.events[round_index % len(self.events)]


GradientSource = Callable[[int], Optional[list[float]]]
