"""Deterministic synthetic training workload for equivalence checks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence, Tuple


@dataclass(frozen=True)
class Sample:
    x: Tuple[float, ...]
    y: float


@dataclass(frozen=True)
class MicroBatchSpec:
    sequence_id: int
    samples: Tuple[Sample, ...]

    @property
    def sample_count(self) -> int:
        return len(self.samples)


def _lcg_values(seed: int, count: int, modulus: int = 1 << 32) -> List[float]:
    state = int(seed) & (modulus - 1)
    values: List[float] = []
    for _ in range(count):
        state = (1664525 * state + 1013904223) & (modulus - 1)
        values.append(state / float(modulus))
    return values


def make_samples(total_samples: int, dim: int, seed: int = 20261209) -> List[Sample]:
    """Create stable sample features and a nonzero deterministic target."""
    if total_samples < 0 or dim < 1:
        raise ValueError("total_samples must be >= 0 and dim >= 1")
    values = _lcg_values(seed, total_samples * (dim + 1))
    samples: List[Sample] = []
    cursor = 0
    for index in range(total_samples):
        x = tuple(2.0 * values[cursor + feature] - 1.0 for feature in range(dim))
        cursor += dim
        signal = sum(x) / (dim ** 0.5)
        noise = values[cursor]
        cursor += 1
        y = 0.75 * signal + 0.25 * (2.0 * noise - 1.0)
        samples.append(Sample(x=x, y=y))
    return samples


def dynamic_sizes(
    batch_count: int,
    seed: int = 90,
    min_size: int = 1,
    max_size: int = 8,
) -> List[int]:
    if batch_count < 0 or min_size < 1 or max_size < min_size:
        raise ValueError("invalid dynamic batch-size range")
    widths = _lcg_values(seed, batch_count)
    span = max_size - min_size + 1
    return [min_size + int(value * span) for value in widths]


def make_specs_from_sizes(
    sizes: Sequence[int],
    dim: int = 8,
    seed: int = 20261209,
) -> List[MicroBatchSpec]:
    total = sum(int(size) for size in sizes)
    samples = make_samples(total, dim, seed=seed)
    specs: List[MicroBatchSpec] = []
    offset = 0
    for sequence_id, size in enumerate(sizes):
        size_value = int(size)
        if size_value < 0:
            raise ValueError("micro-batch sizes must be >= 0")
        batch_samples = tuple(samples[offset:offset + size_value])
        offset += size_value
        specs.append(MicroBatchSpec(sequence_id=sequence_id, samples=batch_samples))
    return specs


def initial_parameters(dim: int, seed: int = 7) -> List[float]:
    """Return ``dim`` weights followed by one bias."""
    if dim < 1:
        raise ValueError("dim must be >= 1")
    values = _lcg_values(seed, dim + 1)
    return [0.08 * (value - 0.5) for value in values]


def compute_gradient_sum(
    samples: Sequence[Sample],
    parameters: Sequence[float],
) -> List[float]:
    """Sum gradients of ``0.5 * (prediction - y)^2`` for a micro-batch.

    Parameter layout is ``[weight_0, ..., weight_{dim-1}, bias]``.
    """
    if len(parameters) < 2:
        raise ValueError("parameters must contain at least one weight and bias")
    dim = len(parameters) - 1
    gradient = [0.0] * len(parameters)
    for sample in samples:
        if len(sample.x) != dim:
            raise ValueError("sample feature dimension does not match parameters")
        prediction = parameters[-1]
        for feature, value in enumerate(sample.x):
            prediction += parameters[feature] * value
        residual = prediction - sample.y
        for feature, value in enumerate(sample.x):
            gradient[feature] += residual * value
        gradient[-1] += residual
    return gradient
