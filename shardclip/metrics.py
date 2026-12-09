"""Acceptance accounting for clipping protocol efficiency."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class AcceptanceThresholds:
    parameter_tolerance: float = 1e-6
    min_communication_reduction: float = 0.30
    max_memory_growth: float = 0.20


@dataclass(frozen=True, slots=True)
class CommunicationBenefit:
    baseline_bytes: int
    protocol_bytes: int
    raw_reduction: float
    credited_reduction: float
    valid: bool


@dataclass(frozen=True, slots=True)
class MemoryBenefit:
    baseline_extra_bytes: int
    protocol_extra_bytes: int
    growth_ratio: float
    valid: bool


@dataclass(frozen=True, slots=True)
class AcceptanceReport:
    thresholds: AcceptanceThresholds
    max_parameter_error: float
    equivalence_valid: bool
    communication: CommunicationBenefit
    memory: MemoryBenefit
    passed: bool


def communication_benefit(
    *,
    world_size: int,
    local_elements: int,
    bytes_per_parameter: int,
    protocol_bytes_per_worker: int,
    max_parameter_error: float,
    tolerance: float,
) -> CommunicationBenefit:
    """Compare against a dense ring all-gather of every gradient shard.

    A ring all-gather sends ``(world_size - 1)`` shards per worker. The scalar
    protocol is credited only when numerical equivalence is valid.
    """
    if world_size < 2:
        raise ValueError("world_size must be at least two")
    if local_elements < 1:
        raise ValueError("local_elements must be positive")
    baseline = (world_size - 1) * local_elements * bytes_per_parameter
    raw_reduction = max(0.0, 1.0 - protocol_bytes_per_worker / baseline)
    valid = max_parameter_error <= tolerance
    credited = raw_reduction if valid else 0.0
    return CommunicationBenefit(
        baseline_bytes=baseline,
        protocol_bytes=protocol_bytes_per_worker,
        raw_reduction=raw_reduction,
        credited_reduction=credited,
        valid=valid,
    )


def memory_benefit(
    *,
    world_size: int,
    local_elements: int,
    bytes_per_parameter: int,
    protocol_extra_bytes: int,
    max_growth: float,
) -> MemoryBenefit:
    """Compare fixed clipping workspace with a dense all-gather buffer."""
    baseline = (world_size - 1) * local_elements * bytes_per_parameter
    growth = protocol_extra_bytes / baseline
    return MemoryBenefit(
        baseline_extra_bytes=baseline,
        protocol_extra_bytes=protocol_extra_bytes,
        growth_ratio=growth,
        valid=growth <= max_growth,
    )


def evaluate_acceptance(
    *,
    world_size: int,
    local_elements: int,
    bytes_per_parameter: int,
    protocol_bytes_per_worker: int,
    protocol_extra_bytes: int,
    max_parameter_error: float,
    thresholds: AcceptanceThresholds | None = None,
) -> AcceptanceReport:
    """Evaluate all release gates, voiding comm credit on numerical failure."""
    limits = thresholds or AcceptanceThresholds()
    communication = communication_benefit(
        world_size=world_size,
        local_elements=local_elements,
        bytes_per_parameter=bytes_per_parameter,
        protocol_bytes_per_worker=protocol_bytes_per_worker,
        max_parameter_error=max_parameter_error,
        tolerance=limits.parameter_tolerance,
    )
    memory = memory_benefit(
        world_size=world_size,
        local_elements=local_elements,
        bytes_per_parameter=bytes_per_parameter,
        protocol_extra_bytes=protocol_extra_bytes,
        max_growth=limits.max_memory_growth,
    )
    equivalent = max_parameter_error <= limits.parameter_tolerance
    comm_ok = (
        communication.valid
        and communication.credited_reduction
        >= limits.min_communication_reduction
    )
    return AcceptanceReport(
        thresholds=limits,
        max_parameter_error=max_parameter_error,
        equivalence_valid=equivalent,
        communication=communication,
        memory=memory,
        passed=equivalent and comm_ok and memory.valid,
    )
