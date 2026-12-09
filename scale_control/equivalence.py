"""Numerical equivalence against a high-precision training path.

Both paths consume the *same* canonical gradient stream and the *same*
controller decision schedule (commit/skip positions and scale exponents).
The high-precision path updates FP64 master parameters directly; the
scale-controlled path applies the scale, optionally rounds through real FP16
with error feedback, unscales and updates an independent FP64 parameter copy.

This isolates the question the requirement asks: does the scale-control module
distort the final parameters relative to the high-precision path by more than
1e-6?
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Any, Sequence

from .controller import (
    ACTION_COMMIT,
    AdaptiveScaleController,
    ControllerConfig,
)
from .lowprec import MODE_EXACT, MODE_FP16, ScaledLowPrecisionKernel, vector_max_abs
from .optimizer import SGD


EQUIVALENCE_TOLERANCE = 1e-6
EXACT_MODE_TOLERANCE = 1e-12


def coherent_gradient_stream(seed: int = 42, rounds: int = 4096,
                             dimension: int = 16) -> list[list[float]]:
    """Smooth, mutually aligned gradients resembling a converging training run."""
    rng = random.Random(seed)
    direction = [rng.uniform(0.5, 1.0) * (1.0 if rng.random() > 0.25 else -1.0)
                 for _ in range(dimension)]
    stream: list[list[float]] = []
    for t in range(rounds):
        envelope = 1.0 - 0.55 * t / rounds + 0.04 * math.sin(t / 37.0)
        stream.append([
            envelope * direction[i] + rng.gauss(0.0, 0.012)
            for i in range(dimension)
        ])
    return stream


def max_relative_parameter_gap(reference: Sequence[float],
                               candidate: Sequence[float]) -> tuple[float, float]:
    """Max over coordinates of ``|a-b| / max(1, |reference|)`` plus abs gap."""
    if len(reference) != len(candidate):
        raise ValueError("parameter length mismatch")
    relative = 0.0
    absolute = 0.0
    for ref, cand in zip(reference, candidate):
        absolute = max(absolute, abs(ref - cand))
        denominator = max(1.0, abs(ref))
        relative = max(relative, abs(ref - cand) / denominator)
    return relative, absolute


@dataclass
class EquivalenceResult:
    mode: str
    compensate: bool
    rounds: int
    commits: int
    overflow_skips: int
    relative_gap: float
    absolute_gap: float
    tolerance: float
    passed: bool
    reference_params: list[float]
    controlled_params: list[float]
    scale_exponents: list[int]
    actions: list[str]

    def to_report(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "compensate": self.compensate,
            "rounds": self.rounds,
            "commits": self.commits,
            "overflow_skips": self.overflow_skips,
            "relative_gap": self.relative_gap,
            "absolute_gap": self.absolute_gap,
            "tolerance": self.tolerance,
            "passed": self.passed,
        }


def run_equivalence(
    stream: Sequence[Sequence[float]] | None = None,
    *,
    rounds: int = 4096,
    dimension: int = 16,
    seed: int = 42,
    lr: float = 0.01,
    mode: str = MODE_FP16,
    compensate: bool = True,
    config: ControllerConfig | None = None,
    tolerance: float = EQUIVALENCE_TOLERANCE,
) -> EquivalenceResult:
    stream = stream if stream is not None else coherent_gradient_stream(
        seed=seed, rounds=rounds, dimension=dimension,
    )
    dimension = len(stream[0])
    config = config or ControllerConfig(init_exp=15, growth_interval=1)

    oracle = SGD([0.0] * dimension, lr=lr, momentum=0.0)
    controlled = SGD([0.0] * dimension, lr=lr, momentum=0.0)
    controller = AdaptiveScaleController(config)
    kernel = ScaledLowPrecisionKernel(mode=mode, compensate=compensate)
    kernel.reset(dimension)

    scale_exponents: list[int] = []
    actions: list[str] = []
    commits = 0
    overflow_skips = 0
    for t, gradient in enumerate(stream):
        gmax = vector_max_abs(gradient)
        verdict = controller.observe(gmax, finite=True, round_index=t)
        actions.append(verdict.action)
        scale_exponents.append(verdict.used_exp)
        if verdict.action != ACTION_COMMIT:
            overflow_skips += 1
            continue
        # High-precision path: exact canonical gradient update.
        oracle.step(gradient)
        # Scale-controlled low-precision path on the same schedule.
        applied = kernel.apply(gradient, verdict.used_exp)
        controlled.step(applied)
        commits += 1

    relative, absolute = max_relative_parameter_gap(oracle.params, controlled.params)
    return EquivalenceResult(
        mode=mode,
        compensate=compensate,
        rounds=len(stream),
        commits=commits,
        overflow_skips=overflow_skips,
        relative_gap=relative,
        absolute_gap=absolute,
        tolerance=tolerance,
        passed=relative <= tolerance,
        reference_params=list(oracle.params),
        controlled_params=list(controlled.params),
        scale_exponents=scale_exponents,
        actions=actions,
    )


def equivalence_report() -> dict[str, Any]:
    """Run both numerical modes and return the acceptance summary."""
    exact = run_equivalence(mode=MODE_EXACT, compensate=False,
                           tolerance=EXACT_MODE_TOLERANCE)
    fp16_ef = run_equivalence(mode=MODE_FP16, compensate=True,
                              tolerance=EQUIVALENCE_TOLERANCE)
    fp16_plain = run_equivalence(mode=MODE_FP16, compensate=False,
                                 tolerance=EQUIVALENCE_TOLERANCE)
    return {
        "exact_scale": exact.to_report(),
        "fp16_error_feedback": fp16_ef.to_report(),
        "fp16_plain_diagnostic": fp16_plain.to_report(),
        "all_gates_passed": exact.passed and fp16_ef.passed,
    }
