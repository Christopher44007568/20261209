"""Exception types for identity-preserving online clustering."""

from __future__ import annotations


class StableClusterError(Exception):
    """Base class for all stable clustering errors."""


class InvalidVectorError(StableClusterError):
    """Raised when a vector has the wrong dimension or non-finite values."""


class DuplicateSampleError(StableClusterError):
    """Raised when a known sample ID is reused with a different vector."""


class ClusterNotFoundError(StableClusterError):
    """Raised when a cluster or lineage alias cannot be resolved."""


class ClusterOperationError(StableClusterError):
    """Raised when merge or split arguments are invalid."""


class ClusterBudgetExceededError(StableClusterError):
    """Raised when an optional hard resident-cluster budget is exceeded."""


class UnsupportedMetricError(StableClusterError):
    """Raised for an unknown distance metric."""
