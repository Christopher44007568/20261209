"""Data models for snapshot ingest and merge reporting."""

from __future__ import annotations

import array
from dataclasses import dataclass, field
from enum import Enum


class TensorRole(str, Enum):
    """How a tensor participates in the weighted merge.

    Every role is combined with the same sample-count weighting.  Keeping
    the role explicit lets callers verify that parameters, the momentum
    buffer and the smoothed (EMA) copy all travel together and stay aligned.
    """

    PARAMETER = "parameter"
    MOMENTUM = "momentum"
    EMA = "ema"


class RejectReason(str, Enum):
    """Deterministic reason codes for snapshots that never enter a merge."""

    PLACEHOLDER = "placeholder"
    STALE_VERSION = "stale_version"
    DUPLICATE = "duplicate"
    UNKNOWN_MEMBER = "unknown_member"
    TENSOR_MISMATCH = "tensor_mismatch"
    MALFORMED = "malformed"


@dataclass(frozen=True, slots=True)
class TensorSpec:
    """Declarative description of one tensor carried by every snapshot."""

    name: str
    role: TensorRole


@dataclass(frozen=True, slots=True)
class RejectedSnapshot:
    """A snapshot dropped before it could influence the merge."""

    path: str
    member_id: str | None
    version: int | None
    reason: RejectReason
    detail: str


@dataclass(slots=True)
class Snapshot:
    """One validated member snapshot ready to be merged.

    ``tensors`` maps the canonical tensor name to a flat float array.
    ``weight`` is the member's sample cardinality for that snapshot and is
    always a positive integer.
    """

    member_id: str
    version: int
    sample_count: int
    tensors: dict[str, array.array]
    path: str


@dataclass(frozen=True, slots=True)
class IncludedSnapshot:
    """Bookkeeping for a snapshot that contributed to the output."""

    member_id: str
    version: int
    sample_count: int
    path: str


@dataclass(slots=True)
class MergeResult:
    """Outcome of combining the winning snapshot per member."""

    version: int
    total_sample_count: int
    tensors: dict[str, array.array]
    included: list[IncludedSnapshot] = field(default_factory=list)
    rejected: list[RejectedSnapshot] = field(default_factory=list)

    @property
    def member_count(self) -> int:
        return len(self.included)
