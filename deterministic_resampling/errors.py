"""Domain-specific exceptions for deterministic resampling."""


class ResamplingError(ValueError):
    """Base class for invalid resampling input or configuration."""


class CheckpointError(RuntimeError):
    """Base class for checkpoint-related failures."""


class CheckpointMismatchError(CheckpointError):
    """A checkpoint belongs to different data or configuration."""


class CheckpointConflictError(CheckpointError):
    """A checkpoint path is already owned by another run."""

