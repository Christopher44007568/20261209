"""Deterministic, order-independent bootstrap confidence intervals."""

from .errors import (
    CheckpointConflictError,
    CheckpointError,
    CheckpointMismatchError,
    ResamplingError,
)
from .models import (
    BatchBootstrapResult,
    BootstrapResult,
    BootstrapStatus,
)
from .core import bootstrap_ci, bootstrap_ci_batch
from .rng import RNG_ALGORITHM, coerce_seed, resample_indices

__version__ = "0.1.0"

__all__ = [
    "BatchBootstrapResult",
    "BootstrapResult",
    "BootstrapStatus",
    "CheckpointConflictError",
    "CheckpointError",
    "CheckpointMismatchError",
    "RNG_ALGORITHM",
    "ResamplingError",
    "__version__",
    "bootstrap_ci",
    "bootstrap_ci_batch",
    "coerce_seed",
    "resample_indices",
]
