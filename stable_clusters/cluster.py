"""Mutable cluster state with incremental sufficient statistics."""

from __future__ import annotations

import math
from typing import Hashable


class ClusterState:
    """A live cluster and the compact data needed for stable maintenance."""

    __slots__ = (
        "cluster_id",
        "born_sequence",
        "anchor_sample_id",
        "parent_id",
        "members",
        "vectors",
        "count",
        "sum_values",
        "sum_squares",
        "centroid",
        "status",
        "merged_into",
        "children",
        "merged_from",
        "revision",
        "lineage_events",
    )

    def __init__(
        self,
        cluster_id: str,
        born_sequence: int,
        *,
        anchor_sample_id: Hashable | None = None,
        parent_id: str | None = None,
        dimension: int,
    ) -> None:
        self.cluster_id = cluster_id
        self.born_sequence = born_sequence
        self.anchor_sample_id = anchor_sample_id
        self.parent_id = parent_id
        self.members: dict[Hashable, None] = {}
        self.vectors: dict[Hashable, tuple[float, ...]] = {}
        self.count = 0
        self.sum_values = [0.0] * dimension
        self.sum_squares = [0.0] * dimension
        self.centroid = [0.0] * dimension
        self.status = "active"
        self.merged_into: str | None = None
        self.children: list[str] = []
        self.merged_from: list[str] = []
        self.revision = 0
        self.lineage_events: list[int] = []

    @property
    def dimension(self) -> int:
        return len(self.sum_values)

    def add(self, sample_id: Hashable, vector: tuple[float, ...]) -> None:
        if sample_id in self.members:
            raise ValueError(f"sample {sample_id!r} already belongs to {self.cluster_id}")
        self.members[sample_id] = None
        self.vectors[sample_id] = vector
        self.count += 1
        for index, value in enumerate(vector):
            self.sum_values[index] += value
            self.sum_squares[index] += value * value
            self.centroid[index] = self.sum_values[index] / self.count

    def reset_statistics(self) -> None:
        self.count = 0
        for index in range(self.dimension):
            self.sum_values[index] = 0.0
            self.sum_squares[index] = 0.0
            self.centroid[index] = 0.0

    def rebuild(self, items: list[tuple[Hashable, tuple[float, ...]]]) -> None:
        self.members.clear()
        self.vectors.clear()
        self.reset_statistics()
        for sample_id, vector in items:
            self.add(sample_id, vector)

    def merge_statistics(self, other: "ClusterState") -> None:
        if self.dimension != other.dimension:
            raise ValueError("cannot merge clusters with different dimensions")
        self.count += other.count
        for index in range(self.dimension):
            self.sum_values[index] += other.sum_values[index]
            self.sum_squares[index] += other.sum_squares[index]
            self.centroid[index] = self.sum_values[index] / self.count

    def sse(self) -> float:
        """Sum of squared Euclidean distances to the incremental centroid."""
        if self.count <= 1:
            return 0.0
        total = 0.0
        for sum_value, sum_square in zip(self.sum_values, self.sum_squares):
            total += sum_square - (sum_value * sum_value) / self.count
        return max(0.0, total)

    def rms_distance(self) -> float:
        if self.count == 0:
            return 0.0
        return math.sqrt(self.sse() / self.count)

    def centroid_tuple(self) -> tuple[float, ...]:
        return tuple(self.centroid)

    def member_ids(self) -> list[Hashable]:
        return list(self.members.keys())

    def __repr__(self) -> str:
        return f"ClusterState({self.cluster_id!r}, n={self.count}, status={self.status!r})"
