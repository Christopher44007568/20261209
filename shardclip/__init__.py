"""Cross-shard gradient clipping with exact global-norm semantics."""

from .clipping import (
    ClipResult,
    clip_local_shard,
    dense_reference_clip,
    squared_norm,
)
from .metrics import (
    AcceptanceThresholds,
    CommunicationBenefit,
    MemoryBenefit,
    evaluate_acceptance,
)

__all__ = [
    "AcceptanceThresholds",
    "ClipResult",
    "CommunicationBenefit",
    "MemoryBenefit",
    "clip_local_shard",
    "dense_reference_clip",
    "evaluate_acceptance",
    "squared_norm",
]
