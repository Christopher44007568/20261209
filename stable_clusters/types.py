"""Public value objects returned by :class:`StableClusterer`."""

from __future__ import annotations

from dataclasses import dataclass, field
from collections.abc import Mapping, Sequence
from typing import Any, Hashable

SampleId = Hashable
ClusterId = str


@dataclass(frozen=True, slots=True)
class Assignment:
    """The current identity of one observed sample."""

    sample_id: SampleId
    cluster_id: ClusterId
    original_cluster_id: ClusterId
    sequence: int
    distance: float
    action: str
    duplicate: bool = False


@dataclass(frozen=True, slots=True)
class ClusterInfo:
    """Immutable snapshot of one live cluster."""

    cluster_id: ClusterId
    born_sequence: int
    member_count: int
    dimension: int
    centroid: tuple[float, ...]
    rms_distance: float
    anchor_sample_id: SampleId | None
    parent_id: ClusterId | None
    merged_into: ClusterId | None
    children: tuple[ClusterId, ...]
    revision: int


@dataclass(frozen=True, slots=True)
class LineageEvent:
    """One structural identity transition."""

    sequence: int
    kind: str
    cluster_id: ClusterId
    related_ids: tuple[ClusterId, ...] = ()
    sample_ids: tuple[SampleId, ...] = ()
    detail: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class MergeResult:
    """Result of a deterministic cluster merge."""

    survivor_id: ClusterId
    merged_ids: tuple[ClusterId, ...]
    moved_sample_ids: tuple[SampleId, ...]
    event_sequence: int


@dataclass(frozen=True, slots=True)
class SplitResult:
    """Result of a deterministic cluster split."""

    original_id: ClusterId
    retained_id: ClusterId
    child_ids: tuple[ClusterId, ...]
    groups: tuple[tuple[SampleId, ...], ...]
    event_sequence: int


def partition_signature(labels: Mapping[Hashable, str]) -> tuple[tuple[str, ...], ...]:
    """Return an order-independent signature of a sample-to-cluster partition.

    Cluster names are ignored; only the sets of sample IDs in each group matter.
    """

    groups: dict[str, list[Any]] = {}
    for sample_id, cluster_id in labels.items():
        groups.setdefault(str(cluster_id), []).append(sample_id)
    return tuple(
        sorted(tuple(sorted((str(sample_id) for sample_id in members))) for members in groups.values())
    )

VectorLike = Sequence[float]
