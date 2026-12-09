"""Exception types for ckptool."""


class CheckpointError(Exception):
    """Base error for checkpoint operations."""


class CheckpointIntegrityError(CheckpointError):
    """Raised when checkpoint data is missing or fails verification.

    A restore that hits this error is invalid: no state may be
    consumed and no restore-time savings may be claimed from it.
    """


class CheckpointLayoutError(CheckpointError):
    """Raised when a checkpoint directory is malformed."""
