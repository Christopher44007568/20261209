"""Identity-preserving online clustering for continuously arriving vectors."""

from .engine import OnlineClusterer, StableClusterer
from .errors import (
    ClusterBudgetExceededError,
    ClusterNotFoundError,
    ClusterOperationError,
    DuplicateSampleError,
    InvalidVectorError,
    StableClusterError,
    UnsupportedMetricError,
)
from .types import (
    Assignment,
    ClusterInfo,
    LineageEvent,
    MergeResult,
    SplitResult,
    partition_signature,
)

__version__ = "1.0.0"

__all__ = [
    "StableClusterer",
    "OnlineClusterer",
    "Assignment",
    "ClusterInfo",
    "LineageEvent",
    "MergeResult",
    "SplitResult",
    "partition_signature",
    "StableClusterError",
    "InvalidVectorError",
    "DuplicateSampleError",
    "ClusterNotFoundError",
    "ClusterOperationError",
    "ClusterBudgetExceededError",
    "UnsupportedMetricError",
    "__version__",
]
