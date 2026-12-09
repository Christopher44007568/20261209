"""Exception types for the snapshot synchronizer."""

from __future__ import annotations


class SnapMergeError(Exception):
    """Base error for snapshot merge operations."""


class SnapshotFormatError(SnapMergeError):
    """A snapshot directory is malformed or cannot be parsed.

    Nothing from such a snapshot is consumed: it is rejected before any
    state enters the merge, so a broken or partially written snapshot can
    never pollute the result.
    """


class PlaceholderSnapshotError(SnapshotFormatError):
    """Empty placeholder snapshot that carries no tensors."""


class StaleVersionError(SnapshotFormatError):
    """Snapshot parameter version is older than the configured floor."""


class DuplicateSnapshotError(SnapshotFormatError):
    """The same (member, version) pair was submitted more than once."""


class TensorSetMismatchError(SnapshotFormatError):
    """A snapshot does not contain the expected tensor set."""


class NoValidSnapshotError(SnapMergeError):
    """The merge has zero admissible snapshots to combine."""
