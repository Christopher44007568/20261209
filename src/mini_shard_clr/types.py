"""Core data contracts for cross-shard contrastive sample alignment.

The system keys every piece of data by *identity* rather than by position:

* ``row_id`` aligns an anchor row with its own positive and negative records,
  no matter which shard delivered them or in which order;
* ``sample_id`` identifies the shared semantic sample (feature vector +
  semantic weight) in the global canonical table. The same negative sample
  arriving from several shards resolves to exactly one canonical entry.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Hashable, Mapping, Sequence

import torch


class Role(str, Enum):
    """Role of a record inside an anchor row."""

    ANCHOR = "anchor"
    POSITIVE = "positive"
    NEGATIVE = "negative"


class MergeError(RuntimeError):
    """Base class for impossible-to-reconcile shard data."""


class AlignmentError(MergeError):
    """A row receives conflicting anchor/positive identities."""


class ConsistencyError(MergeError):
    """Duplicate sample identities carry disagreeing features/weights."""


class NegativeLeakError(MergeError):
    """A row's negative candidate is the row's anchor or positive sample."""


def id_sort_key(value: Hashable) -> tuple[Any, ...]:
    """Deterministic, total ordering for arbitrary hashable IDs.

    Numeric IDs sort by value; strings/bytes/tuples follow in fixed type
    ranks. The merge result never depends on arrival order.
    """

    if isinstance(value, bool):
        return (0, int(value))
    if isinstance(value, (int, float)):
        return (0, float(value))
    if isinstance(value, str):
        return (1, value)
    if isinstance(value, bytes):
        return (2, value)
    if isinstance(value, tuple):
        return (3, tuple(id_sort_key(part) for part in value))
    return (4, repr(value))


@dataclass(frozen=True)
class ShardRecord:
    """One arrived record.

    ``feature`` is an optional ``[D]`` vector for ``sample_id``. Records may
    reference an externally owned table instead (pass ``feature_table`` to
    :func:`mini_shard_clr.merge.merge_shards`).
    """

    row_id: Hashable
    sample_id: Hashable
    role: Role
    feature: torch.Tensor | None = None
    weight: float = 1.0
    shard_id: Hashable | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.role, Role):
            object.__setattr__(self, "role", Role(self.role))
        if not math.isfinite(float(self.weight)) or self.weight <= 0.0:
            raise ValueError(f"semantic weight must be positive and finite, got {self.weight!r}")
        if self.feature is not None and self.feature.ndim != 1:
            raise ValueError(
                f"record feature must be 1-D [D], got shape {tuple(self.feature.shape)}"
            )


@dataclass
class Shard:
    """A shard is an unordered batch of records produced by one source."""

    shard_id: Hashable
    records: list[ShardRecord] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.records)


@dataclass(frozen=True)
class MergeStats:
    """Deterministic accounting of a merge."""

    records: int
    rows: int
    unique_samples: int
    duplicate_candidate_copies: int
    deduplicated_negatives: int
    cross_shard_samples: int

    def as_dict(self) -> dict[str, int]:
        return {
            "records": self.records,
            "rows": self.rows,
            "unique_samples": self.unique_samples,
            "duplicate_candidate_copies": self.duplicate_candidate_copies,
            "deduplicated_negatives": self.deduplicated_negatives,
            "cross_shard_samples": self.cross_shard_samples,
        }


@dataclass
class MergedBatch:
    """Canonical, order-independent alignment result.

    Index tensors address rows in canonical ``row_ids`` order and samples in
    canonical ``sample_ids`` order, so every loss/gradient path sees the
    exact same alignment.
    """

    row_ids: list[Hashable]
    sample_ids: list[Hashable]
    row_to_index: dict[Hashable, int]
    sample_to_index: dict[Hashable, int]
    embeddings: torch.Tensor
    weights: torch.Tensor
    anchor_idx: torch.LongTensor
    positive_idx: torch.LongTensor
    negative_idx: torch.LongTensor
    negative_mask: torch.BoolTensor
    negative_counts: torch.LongTensor
    stats: MergeStats
    shard_ids: list[Hashable] = field(default_factory=list)

    @property
    def num_rows(self) -> int:
        return len(self.row_ids)

    @property
    def num_samples(self) -> int:
        return len(self.sample_ids)

    @property
    def dim(self) -> int:
        return int(self.embeddings.shape[1])

    @property
    def max_negatives(self) -> int:
        return int(self.negative_idx.shape[1])

    def to(self, device: torch.device | str, dtype: torch.dtype | None = None) -> "MergedBatch":
        """Move all tensors to ``device``/``dtype`` (ID lists stay unchanged)."""

        return MergedBatch(
            row_ids=self.row_ids,
            sample_ids=self.sample_ids,
            row_to_index=self.row_to_index,
            sample_to_index=self.sample_to_index,
            embeddings=self.embeddings.to(device=device, dtype=dtype or self.embeddings.dtype),
            weights=self.weights.to(device=device, dtype=dtype or self.weights.dtype),
            anchor_idx=self.anchor_idx.to(device),
            positive_idx=self.positive_idx.to(device),
            negative_idx=self.negative_idx.to(device),
            negative_mask=self.negative_mask.to(device),
            negative_counts=self.negative_counts.to(device),
            stats=self.stats,
            shard_ids=self.shard_ids,
        )

    def candidate_ids_by_row(self, row: int) -> list[Hashable]:
        """Return ``[positive_id, negative_id_1, ...]`` for one canonical row."""

        ids = [self.sample_ids[int(self.positive_idx[row])]]
        for slot in range(self.max_negatives):
            if bool(self.negative_mask[row, slot]):
                ids.append(self.sample_ids[int(self.negative_idx[row, slot])])
        return ids
