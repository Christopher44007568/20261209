"""Deterministic, version-safe synchronization of training snapshots."""

from .errors import (
    DuplicateSnapshotError,
    NoValidSnapshotError,
    PlaceholderSnapshotError,
    SnapMergeError,
    SnapshotFormatError,
    StaleVersionError,
    TensorSetMismatchError,
)
from .merger import (
    SnapshotSynchronizer,
    max_abs_diff,
    merge_directories,
    relative_diff,
)
from .model import (
    IncludedSnapshot,
    MergeResult,
    RejectedSnapshot,
    RejectReason,
    Snapshot,
    TensorRole,
    TensorSpec,
)
from .recovery import RecoveryReport, recover
from .snapshot import load_snapshot, write_snapshot

__all__ = [
    "DuplicateSnapshotError",
    "IncludedSnapshot",
    "MergeResult",
    "NoValidSnapshotError",
    "PlaceholderSnapshotError",
    "RecoveryReport",
    "RejectReason",
    "RejectedSnapshot",
    "SnapMergeError",
    "Snapshot",
    "SnapshotFormatError",
    "SnapshotSynchronizer",
    "StaleVersionError",
    "TensorRole",
    "TensorSetMismatchError",
    "TensorSpec",
    "load_snapshot",
    "max_abs_diff",
    "merge_directories",
    "recover",
    "relative_diff",
    "write_snapshot",
]

__version__ = "1.0.0"
