"""Public exception types for actrecompute."""

from __future__ import annotations


class ActRecomputeError(RuntimeError):
    """Base class for all deterministic runtime failures."""


class CancellationRequested(ActRecomputeError):
    """Raised at a safe boundary after a cancellation was requested."""

    def __init__(self, message: str, counters: object | None = None) -> None:
        super().__init__(message)
        self.counters = counters


class CheckpointIntegrityError(ActRecomputeError):
    """Raised when a checkpoint is truncated, tampered with, or incompatible."""


class ConfigurationError(ValueError):
    """Raised for an invalid recomputation or training configuration."""
