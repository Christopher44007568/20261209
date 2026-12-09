"""Identity-preserving online clustering engine.

The engine never renames a live cluster and never reassigns an existing sample
during ordinary arrival. Merge and split operations are explicit lineage
transitions; old IDs remain resolvable through aliases and events.
"""

from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass, field
from typing import Hashable, Sequence

from .cluster import ClusterState
from .errors import (
    ClusterNotFoundError,
    ClusterOperationError,
    DuplicateSampleError,
    InvalidVectorError,
    UnsupportedMetricError,
)
from .types import Assignment, ClusterInfo, LineageEvent, MergeResult, SplitResult


@dataclass(slots=True)
class SampleRecord:
    sample_id: Hashable
    vector: tuple[float, ...]
    sequence: int
    cluster_id: str
    original_cluster_id: str
    lineage: list[tuple[int, str, str | None, str | None]] = field(default_factory=list)


class StableClusterer:
    """Maintain stable cluster identities for a continuous vector stream."""

    def __init__(
        self,
        radius: float | None = None,
        *,
        metric: str = "euclidean",
        merge_radius: float | None = None,
        split_radius: float | None = None,
        min_split_size: int = 8,
        auto_merge: bool = False,
        auto_split: bool = False,
        cluster_overhead: float = 0.2,
        max_clusters: int | None = None,
    ) -> None:
        if metric not in ("euclidean", "cosine"):
            raise UnsupportedMetricError(f"unsupported metric: {metric!r}")
        if radius is None:
            radius = 0.5 if metric == "euclidean" else 0.25
        if not math.isfinite(radius) or radius <= 0.0:
            raise ValueError("radius must be a positive finite number")
        if not 0.0 <= cluster_overhead <= 10.0:
            raise ValueError("cluster_overhead must be in [0, 10]")
        if min_split_size < 2:
            raise ValueError("min_split_size must be at least 2")
        if max_clusters is not None and max_clusters < 1:
            raise ValueError("max_clusters must be at least 1")

        self.radius = float(radius)
        self.metric = metric
        self.merge_radius = float(self.radius * 0.5 if merge_radius is None else merge_radius)
        self.split_radius = float(self.radius * 1.5 if split_radius is None else split_radius)
        self.min_split_size = int(min_split_size)
        self.auto_merge = bool(auto_merge)
        self.auto_split = bool(auto_split)
        self.cluster_overhead = float(cluster_overhead)
        self.max_clusters = max_clusters

        self._lock = threading.RLock()
        self._dimension: int | None = None
        self._clusters: dict[str, ClusterState] = {}
        self._history: dict[str, ClusterState] = {}
        self._aliases: dict[str, str] = {}
        self._samples: dict[Hashable, SampleRecord] = {}
        self._events: list[LineageEvent] = []

        self._sample_sequence = 0
        self._cluster_sequence = 0
        self._event_sequence = 0
        self._peak_active_clusters = 0
        self._last_update_ns = 0
        self._update_count = 0
        self._total_update_ns = 0
        self._max_update_ns = 0

    @property
    def dimension(self) -> int | None:
        return self._dimension

    @property
    def resident_cluster_count(self) -> int:
        return len(self._clusters)

    @property
    def historical_peak_clusters(self) -> int:
        return self._peak_active_clusters

    @property
    def sample_count(self) -> int:
        return len(self._samples)

    def cluster_ratio(self) -> float:
        if self._peak_active_clusters == 0:
            return 0.0
        return self.resident_cluster_count / self._peak_active_clusters

    def peak_cluster_limit(self, overhead: float | None = None) -> int:
        """Maximum integer resident count allowed by the peak-ratio rule."""
        allowance = self.cluster_overhead if overhead is None else overhead
        if self._peak_active_clusters == 0:
            return 0
        return math.floor(self._peak_active_clusters * (1.0 + allowance) + 1e-12)

    def within_peak_budget(self, overhead: float | None = None) -> bool:
        return self.resident_cluster_count <= self.peak_cluster_limit(overhead)

    def _prepare_vector(self, vector: Sequence[float]) -> tuple[float, ...]:
        try:
            values = tuple(float(value) for value in vector)
        except (TypeError, ValueError) as exc:
            raise InvalidVectorError("vector must contain numeric values") from exc
        if not values:
            raise InvalidVectorError("vector must be non-empty")
        if any(not math.isfinite(value) for value in values):
            raise InvalidVectorError("vector contains NaN or infinity")
        if self._dimension is None:
            self._dimension = len(values)
        elif len(values) != self._dimension:
            raise InvalidVectorError(
                f"expected dimension {self._dimension}, got {len(values)}"
            )
        if self.metric == "cosine":
            norm = math.sqrt(sum(value * value for value in values))
            if norm == 0.0:
                raise InvalidVectorError("cosine metric cannot process a zero vector")
            values = tuple(value / norm for value in values)
        return values

    def _distance_key(self, vector: tuple[float, ...], cluster: ClusterState) -> float:
        if self.metric == "cosine":
            dot_product = sum(x * y for x, y in zip(vector, cluster.sum_values))
            return 1.0 - dot_product / cluster.count
        distance_sq = 0.0
        for x, centroid in zip(vector, cluster.centroid):
            delta = x - centroid
            distance_sq += delta * delta
        return distance_sq

    def _distance_from_key(self, key: float) -> float:
        return key if self.metric == "cosine" else math.sqrt(max(0.0, key))

    def _threshold_key(self) -> float:
        return self.radius if self.metric == "cosine" else self.radius * self.radius

    def _new_sample_id(self, sample_id: Hashable | None) -> Hashable:
        if sample_id is not None:
            return sample_id
        self._sample_sequence += 1
        return f"sample-{self._sample_sequence:07d}"

    def add(
        self,
        vector: Sequence[float],
        sample_id: Hashable | None = None,
    ) -> Assignment:
        started = time.perf_counter_ns()
        with self._lock:
            prepared = self._prepare_vector(vector)
            sample_id = self._new_sample_id(sample_id)
            existing = self._samples.get(sample_id)
            if existing is not None:
                if existing.vector != prepared:
                    raise DuplicateSampleError(
                        f"sample ID {sample_id!r} was already used with another vector"
                    )
                assignment = self._assignment_for(existing, 0.0, "duplicate", True)
                self._record_latency(started)
                return assignment

            record = SampleRecord(
                sample_id=sample_id,
                vector=prepared,
                sequence=len(self._samples) + 1,
                cluster_id="",
                original_cluster_id="",
            )
            self._samples[sample_id] = record

            cluster, distance, action = self._assign_or_create(record, prepared)
            record.cluster_id = cluster.cluster_id
            record.original_cluster_id = cluster.cluster_id
            self._record_peak()

            if self.auto_merge:
                self._auto_merge_updated(record)
            if self.auto_split and record.cluster_id in self._clusters:
                current = self._clusters[record.cluster_id]
                if current.count >= self.min_split_size and self._should_split(current):
                    self.split_cluster(current.cluster_id, k=2)

            assignment = self._assignment_for(record, distance, action, False)
            self._record_latency(started)
            return assignment

    def _record_latency(self, started: int) -> None:
        elapsed = time.perf_counter_ns() - started
        self._last_update_ns = elapsed
        self._update_count += 1
        self._total_update_ns += elapsed
        self._max_update_ns = max(self._max_update_ns, elapsed)

    def _record_peak(self) -> None:
        self._peak_active_clusters = max(
            self._peak_active_clusters, len(self._clusters)
        )

    def _assignment_for(
        self,
        record: SampleRecord,
        distance: float,
        action: str,
        duplicate: bool,
    ) -> Assignment:
        current_id = self.resolve_cluster_id(record.cluster_id)
        return Assignment(
            sample_id=record.sample_id,
            cluster_id=current_id,
            original_cluster_id=record.original_cluster_id,
            sequence=record.sequence,
            distance=distance,
            action=action,
            duplicate=duplicate,
        )

    def _assign_or_create(
        self,
        record: SampleRecord,
        vector: tuple[float, ...],
    ) -> tuple[ClusterState, float, str]:
        threshold = self._threshold_key()
        candidates: list[tuple[float, int, ClusterState]] = []
        for cluster in self._clusters.values():
            key = self._distance_key(vector, cluster)
            if key <= threshold:
                candidates.append((key, cluster.born_sequence, cluster))

        if candidates:
            key, _, cluster = min(candidates, key=lambda item: (item[0], item[1]))
            cluster.add(record.sample_id, vector)
            return cluster, self._distance_from_key(key), "assigned"

        if self.max_clusters is not None and len(self._clusters) >= self.max_clusters:
            cluster = min(
                self._clusters.values(),
                key=lambda item: (self._distance_key(vector, item), item.born_sequence),
            )
            key = self._distance_key(vector, cluster)
            cluster.add(record.sample_id, vector)
            return cluster, self._distance_from_key(key), "budget-assigned"

        cluster = self._create_cluster(record.sample_id, vector)
        return cluster, 0.0, "born"

    def _create_cluster(
        self,
        sample_id: Hashable,
        vector: tuple[float, ...],
        *,
        parent_id: str | None = None,
        anchor_sample_id: Hashable | None = None,
        reason: str = "born",
    ) -> ClusterState:
        self._cluster_sequence += 1
        cluster_id = f"cluster-{self._cluster_sequence:06d}"
        cluster = ClusterState(
            cluster_id,
            self._cluster_sequence,
            anchor_sample_id=anchor_sample_id if anchor_sample_id is not None else sample_id,
            parent_id=parent_id,
            dimension=len(vector),
        )
        cluster.add(sample_id, vector)
        self._clusters[cluster_id] = cluster
        self._history[cluster_id] = cluster
        self._append_event(
            "born",
            cluster_id,
            (cluster_id,),
            (sample_id,),
            {"reason": reason, "parent_id": parent_id},
        )
        return cluster

    def _append_event(
        self,
        kind: str,
        cluster_id: str,
        related_ids: tuple[str, ...] = (),
        sample_ids: tuple[Hashable, ...] = (),
        detail: dict | None = None,
    ) -> LineageEvent:
        self._event_sequence += 1
        event = LineageEvent(
            sequence=self._event_sequence,
            kind=kind,
            cluster_id=cluster_id,
            related_ids=tuple(related_ids),
            sample_ids=tuple(sample_ids),
            detail=detail or {},
        )
        self._events.append(event)
        return event

    def resolve_cluster_id(self, cluster_id: str) -> str:
        current = cluster_id
        seen: set[str] = set()
        while current in self._aliases:
            if current in seen:
                raise ClusterOperationError(f"cluster alias cycle at {current!r}")
            seen.add(current)
            current = self._aliases[current]
        if current not in self._clusters:
            raise ClusterNotFoundError(f"unknown cluster identity: {cluster_id!r}")
        return current

    def labels(self) -> dict[Hashable, str]:
        with self._lock:
            return {
                sample_id: self.resolve_cluster_id(record.cluster_id)
                for sample_id, record in self._samples.items()
            }

    def get_assignment(self, sample_id: Hashable) -> Assignment:
        with self._lock:
            record = self._samples.get(sample_id)
            if record is None:
                raise KeyError(f"unknown sample ID: {sample_id!r}")
            cluster = self._clusters[self.resolve_cluster_id(record.cluster_id)]
            distance = self._distance_from_key(self._distance_key(record.vector, cluster))
            return self._assignment_for(record, distance, "current", False)

    def cluster_members(self, cluster_id: str) -> list[Hashable]:
        with self._lock:
            current_id = self.resolve_cluster_id(cluster_id)
            return self._clusters[current_id].member_ids()

    def cluster_info(self, cluster_id: str) -> ClusterInfo:
        with self._lock:
            current_id = self.resolve_cluster_id(cluster_id)
            cluster = self._clusters[current_id]
            return ClusterInfo(
                cluster_id=cluster.cluster_id,
                born_sequence=cluster.born_sequence,
                member_count=cluster.count,
                dimension=cluster.dimension,
                centroid=cluster.centroid_tuple(),
                rms_distance=cluster.rms_distance(),
                anchor_sample_id=cluster.anchor_sample_id,
                parent_id=cluster.parent_id,
                merged_into=cluster.merged_into,
                children=tuple(cluster.children),
                revision=cluster.revision,
            )

    def clusters(self) -> list[ClusterInfo]:
        with self._lock:
            return [
                self.cluster_info(cluster_id)
                for cluster_id in sorted(
                    self._clusters, key=lambda cid: self._clusters[cid].born_sequence
                )
            ]

    def lineage_events(self) -> tuple[LineageEvent, ...]:
        with self._lock:
            return tuple(self._events)

    def stats(self) -> dict[str, float | int | bool]:
        with self._lock:
            return {
                "samples": len(self._samples),
                "active_clusters": len(self._clusters),
                "historical_peak_clusters": self._peak_active_clusters,
                "cluster_ratio": self.cluster_ratio(),
                "peak_budget_limit": self.peak_cluster_limit(),
                "within_peak_budget": self.within_peak_budget(),
                "merged_identity_aliases": len(self._aliases),
                "lineage_events": len(self._events),
                "last_update_ms": self._last_update_ns / 1_000_000.0,
                "mean_update_ms": (
                    self._total_update_ns / self._update_count / 1_000_000.0
                    if self._update_count
                    else 0.0
                ),
                "max_update_ms": self._max_update_ns / 1_000_000.0,
            }

    def merge_clusters(
        self,
        cluster_ids: Sequence[str],
        *,
        reason: str = "manual",
    ) -> MergeResult:
        with self._lock:
            resolved: list[str] = []
            for cluster_id in cluster_ids:
                current_id = self.resolve_cluster_id(cluster_id)
                if current_id not in resolved:
                    resolved.append(current_id)
            if len(resolved) < 2:
                raise ClusterOperationError("merge requires at least two distinct live clusters")

            states = [self._clusters[cluster_id] for cluster_id in resolved]
            survivor = min(states, key=lambda cluster: (cluster.born_sequence, cluster.cluster_id))
            sources = [cluster for cluster in states if cluster is not survivor]
            moved: list[Hashable] = []
            event_sequence = self._event_sequence + 1

            for source in sources:
                for sample_id, vector in list(source.vectors.items()):
                    survivor.add(sample_id, vector)
                    record = self._samples[sample_id]
                    record.cluster_id = survivor.cluster_id
                    record.lineage.append(
                        (event_sequence, "merge", source.cluster_id, survivor.cluster_id)
                    )
                    moved.append(sample_id)

                source.status = "merged"
                source.merged_into = survivor.cluster_id
                source.revision += 1
                source.members.clear()
                source.vectors.clear()
                self._aliases[source.cluster_id] = survivor.cluster_id
                del self._clusters[source.cluster_id]
                survivor.merged_from.append(source.cluster_id)
                survivor.revision += 1

            event = self._append_event(
                "merge",
                survivor.cluster_id,
                tuple(source.cluster_id for source in sources),
                tuple(moved),
                {"reason": reason},
            )
            self._record_peak()
            return MergeResult(
                survivor_id=survivor.cluster_id,
                merged_ids=tuple(source.cluster_id for source in sources),
                moved_sample_ids=tuple(moved),
                event_sequence=event.sequence,
            )

    def _centroid_distance_key(self, left: ClusterState, right: ClusterState) -> float:
        if self.metric == "cosine":
            left_norm = math.sqrt(sum(value * value for value in left.centroid))
            right_norm = math.sqrt(sum(value * value for value in right.centroid))
            if left_norm == 0.0 or right_norm == 0.0:
                return 2.0
            similarity = sum(
                x * y for x, y in zip(left.centroid, right.centroid)
            ) / (left_norm * right_norm)
            return 1.0 - max(-1.0, min(1.0, similarity))
        return sum((x - y) ** 2 for x, y in zip(left.centroid, right.centroid))

    def _merge_threshold_key(self) -> float:
        return self.merge_radius if self.metric == "cosine" else self.merge_radius ** 2

    def _auto_merge_updated(self, record: SampleRecord) -> None:
        current_id = self.resolve_cluster_id(record.cluster_id)
        updated = self._clusters[current_id]
        nearest: ClusterState | None = None
        nearest_key = math.inf
        for cluster in self._clusters.values():
            if cluster is updated:
                continue
            key = self._centroid_distance_key(updated, cluster)
            if key < nearest_key:
                nearest_key = key
                nearest = cluster
        if nearest is not None and nearest_key <= self._merge_threshold_key():
            self.merge_clusters([updated.cluster_id, nearest.cluster_id], reason="auto-proximity")

    def _should_split(self, cluster: ClusterState) -> bool:
        return cluster.count >= self.min_split_size and cluster.rms_distance() > self.split_radius

    @staticmethod
    def _euclidean_squared(left: tuple[float, ...], right: tuple[float, ...]) -> float:
        return sum((x - y) * (x - y) for x, y in zip(left, right))

    def _deterministic_seeds(
        self,
        items: list[tuple[Hashable, tuple[float, ...]]],
        k: int,
        anchor_id: Hashable | None,
    ) -> list[tuple[float, ...]]:
        vectors = [vector for _, vector in items]
        founder_index = 0
        if anchor_id is not None:
            for index, (sample_id, _) in enumerate(items):
                if sample_id == anchor_id:
                    founder_index = index
                    break
        seeds = [vectors[founder_index]]
        while len(seeds) < k:
            chosen_index = 0
            farthest_distance = -1.0
            for index, vector in enumerate(vectors):
                distance_to_seeds = min(
                    self._euclidean_squared(vector, seed) for seed in seeds
                )
                if distance_to_seeds > farthest_distance:
                    farthest_distance = distance_to_seeds
                    chosen_index = index
            seeds.append(vectors[chosen_index])
        return seeds

    def _lloyd_assignments(
        self,
        vectors: list[tuple[float, ...]],
        seeds: list[tuple[float, ...]],
        k: int,
        max_iterations: int,
    ) -> list[int]:
        centroids = [tuple(seed) for seed in seeds]
        assignments = [0] * len(vectors)
        dimension = len(vectors[0])

        for _ in range(max(1, max_iterations)):
            next_assignments: list[int] = []
            for vector in vectors:
                best_group = min(
                    range(k),
                    key=lambda group: (
                        self._euclidean_squared(vector, centroids[group]),
                        group,
                    ),
                )
                next_assignments.append(best_group)

            if next_assignments == assignments:
                return next_assignments
            assignments = next_assignments

            sums = [[0.0] * dimension for _ in range(k)]
            counts = [0] * k
            for vector, group in zip(vectors, assignments):
                counts[group] += 1
                for index, value in enumerate(vector):
                    sums[group][index] += value
            for group in range(k):
                if counts[group]:
                    centroids[group] = tuple(
                        value / counts[group] for value in sums[group]
                    )
                else:
                    centroids[group] = seeds[group]
        return assignments

    def split_cluster(
        self,
        cluster_id: str,
        *,
        k: int = 2,
        seed_sample_ids: Sequence[Hashable] | None = None,
        seed_vectors: Sequence[Sequence[float]] | None = None,
        max_iterations: int = 25,
    ) -> SplitResult:
        with self._lock:
            current_id = self.resolve_cluster_id(cluster_id)
            cluster = self._clusters[current_id]
            if cluster.count < 2:
                raise ClusterOperationError("cannot split a cluster with fewer than two samples")
            if seed_sample_ids is not None and seed_vectors is not None:
                raise ClusterOperationError("provide either seed_sample_ids or seed_vectors")

            items = list(cluster.vectors.items())
            vectors = [vector for _, vector in items]

            if seed_sample_ids is not None:
                seeds: list[tuple[float, ...]] = []
                for sample_id in seed_sample_ids:
                    if sample_id not in cluster.vectors:
                        raise ClusterOperationError(
                            f"seed sample {sample_id!r} is not in cluster {current_id}"
                        )
                    seeds.append(cluster.vectors[sample_id])
                k = len(seeds)
            elif seed_vectors is not None:
                seeds = [self._prepare_vector(seed) for seed in seed_vectors]
                k = len(seeds)
            else:
                if not isinstance(k, int) or k < 2 or k > cluster.count:
                    raise ClusterOperationError(
                        f"k must be an integer in [2, {cluster.count}]"
                    )
                seeds = self._deterministic_seeds(items, k, cluster.anchor_sample_id)

            if not 2 <= k <= cluster.count:
                raise ClusterOperationError(f"split requires 2 <= k <= {cluster.count}")

            assignments = self._lloyd_assignments(vectors, seeds, k, max_iterations)
            groups: list[list[Hashable]] = [[] for _ in range(k)]
            for item_index, group_index in enumerate(assignments):
                groups[group_index].append(items[item_index][0])
            if any(not group for group in groups):
                raise ClusterOperationError("split produced an empty child cluster")

            anchor_id = cluster.anchor_sample_id
            retained_index = next(
                (index for index, group in enumerate(groups) if anchor_id in group),
                0,
            )
            group_items = [
                [(sample_id, cluster.vectors[sample_id]) for sample_id in group]
                for group in groups
            ]

            cluster.rebuild(group_items[retained_index])
            cluster.revision += 1
            target_by_group: dict[int, str] = {retained_index: current_id}
            child_ids: list[str] = []

            for group_index, members in enumerate(group_items):
                if group_index == retained_index:
                    continue
                first_sample_id, first_vector = members[0]
                child = self._create_cluster(
                    first_sample_id,
                    first_vector,
                    parent_id=current_id,
                    anchor_sample_id=first_sample_id,
                    reason="split",
                )
                for sample_id, vector in members[1:]:
                    child.add(sample_id, vector)
                cluster.children.append(child.cluster_id)
                target_by_group[group_index] = child.cluster_id
                child_ids.append(child.cluster_id)

            all_sample_ids: list[Hashable] = []
            for group_index, group in enumerate(groups):
                target_id = target_by_group[group_index]
                for sample_id in group:
                    self._samples[sample_id].cluster_id = target_id
                    all_sample_ids.append(sample_id)

            event = self._append_event(
                "split",
                current_id,
                tuple(child_ids),
                tuple(all_sample_ids),
                {
                    "k": k,
                    "retained_group": retained_index,
                    "groups": [tuple(map(str, group)) for group in groups],
                },
            )
            for group_index, group in enumerate(groups):
                target_id = target_by_group[group_index]
                for sample_id in group:
                    self._samples[sample_id].lineage.append(
                        (event.sequence, "split", current_id, target_id)
                    )

            self._record_peak()
            return SplitResult(
                original_id=current_id,
                retained_id=current_id,
                child_ids=tuple(child_ids),
                groups=tuple(tuple(group) for group in groups),
                event_sequence=event.sequence,
            )

    def update(
        self,
        vector: Sequence[float],
        sample_id: Hashable | None = None,
    ) -> Assignment:
        """Streaming alias for :meth:`add`."""
        return self.add(vector, sample_id)

    def observe(
        self,
        vector: Sequence[float],
        sample_id: Hashable | None = None,
    ) -> Assignment:
        """Streaming alias for :meth:`add`."""
        return self.add(vector, sample_id)


OnlineClusterer = StableClusterer
