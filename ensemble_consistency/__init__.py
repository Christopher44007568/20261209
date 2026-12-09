"""Deterministic model-ensemble consistency aggregation."""

from .aggregator import ConsensusAggregator, EnsembleAggregator
from .cli import aggregate_payload
from .model import (
    CompletionStatus,
    ConsistencyStatus,
    EnsembleSnapshot,
    MemberSnapshot,
    SubmissionResult,
    SubmissionStatus,
)

__all__ = [
    "CompletionStatus",
    "ConsensusAggregator",
    "ConsistencyStatus",
    "EnsembleAggregator",
    "EnsembleSnapshot",
    "MemberSnapshot",
    "SubmissionResult",
    "SubmissionStatus",
    "aggregate_payload",
]

__version__ = "1.0.0"
