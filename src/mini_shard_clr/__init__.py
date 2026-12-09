"""mini_shard_clr: cross-shard negative organization and ID-aligned contrastive loss."""

from .loss import (
    chunked_contrastive_loss,
    chunked_train_step,
    grad_relative_error,
    relative_error,
    serial_contrastive_loss,
    serial_train_step,
    zero_grad,
)
from .merge import merge_shards
from .memory import MemoryLedger, model_peak_memory
from .synthetic import SyntheticData, make_synthetic_shards
from .types import (
    AlignmentError,
    ConsistencyError,
    MergedBatch,
    MergeError,
    MergeStats,
    NegativeLeakError,
    Role,
    Shard,
    ShardRecord,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "Role",
    "Shard",
    "ShardRecord",
    "MergedBatch",
    "MergeStats",
    "MergeError",
    "AlignmentError",
    "ConsistencyError",
    "NegativeLeakError",
    "merge_shards",
    "make_synthetic_shards",
    "SyntheticData",
    "serial_contrastive_loss",
    "chunked_contrastive_loss",
    "serial_train_step",
    "chunked_train_step",
    "relative_error",
    "grad_relative_error",
    "zero_grad",
    "model_peak_memory",
    "MemoryLedger",
]
