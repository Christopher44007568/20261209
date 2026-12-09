"""Cross-shard merge and out-of-order ID alignment.

The merge is the correctness heart of the system. It turns an arbitrary
arrival stream of shard records into one canonical :class:`MergedBatch`:

* rows are aligned by ``row_id`` (never by position);
* every ``sample_id`` has exactly one canonical feature vector and one
  semantic weight, verified across every shard that reports it;
* negative candidates are de-duplicated per row by ``sample_id``, so a
  negative copied through several shards contributes exactly one slot and
  one gradient path;
* all canonical orders are deterministic (ID sort), so shuffling arrival
  order yields an identical batch.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Hashable, Mapping, Sequence

import torch

from .types import (
    AlignmentError,
    ConsistencyError,
    MergeError,
    MergedBatch,
    MergeStats,
    NegativeLeakError,
    Role,
    Shard,
    ShardRecord,
    id_sort_key,
)


@dataclass
class _SampleEntry:
    feature: torch.Tensor | None = None
    weight: float = 1.0
    shards: set[Hashable] = field(default_factory=set)


@dataclass
class _RowSlots:
    anchor: Hashable | None = None
    positive: Hashable | None = None
    negatives: dict[Hashable, int] = field(default_factory=dict)


def _features_consistent(a: torch.Tensor, b: torch.Tensor) -> bool:
    if a.shape != b.shape:
        return False
    if a.dtype == b.dtype and a.device == b.device:
        return bool(torch.equal(a, b))
    return bool(torch.allclose(a.to(b.device, b.dtype), b, rtol=1e-6, atol=1e-9))


def merge_shards(
    shards: Sequence[Shard],
    *,
    feature_table: Mapping[Hashable, torch.Tensor] | None = None,
    weight_table: Mapping[Hashable, float] | None = None,
) -> MergedBatch:
    """Merge any number of shards into one canonical aligned batch.

    Parameters
    ----------
    shards:
        Shards in arbitrary order; records inside each shard may also be
        unordered.
    feature_table / weight_table:
        Optional external canonical tables for records that do not carry
        their own feature/weight. When a table is supplied it is the source
        of truth and duplicate record values are checked against it.
    """

    feature_table = feature_table or {}
    weight_table = weight_table or {}

    records: list[ShardRecord] = []
    shard_ids: list[Hashable] = []
    for shard in shards:
        if shard.shard_id not in shard_ids:
            shard_ids.append(shard.shard_id)
        records.extend(shard.records)

    if not records:
        raise MergeError("cannot merge an empty record stream")

    samples: dict[Hashable, _SampleEntry] = {}
    rows: dict[Hashable, _RowSlots] = {}
    deduplicated_negatives = 0

    for record in records:
        sid = record.sample_id
        row = rows.setdefault(record.row_id, _RowSlots())

        feature = record.feature
        if feature is None and sid in feature_table:
            feature = feature_table[sid]
        weight = float(record.weight)
        if sid in weight_table:
            weight = float(weight_table[sid])

        entry = samples.get(sid)
        if entry is None:
            samples[sid] = _SampleEntry(feature=feature, weight=weight)
        else:
            if feature is not None and entry.feature is not None:
                if not _features_consistent(entry.feature, feature):
                    raise ConsistencyError(
                        f"sample {sid!r} arrives with conflicting features from "
                        f"shards {sorted(entry.shards, key=id_sort_key)!r} and "
                        f"{record.shard_id!r}; refusing to merge"
                    )
            elif feature is not None:
                entry.feature = feature
            if not math.isclose(entry.weight, weight, rel_tol=1e-12, abs_tol=0.0):
                raise ConsistencyError(
                    f"sample {sid!r} has inconsistent semantic weight: "
                    f"canonical={entry.weight!r}, arrived={weight!r} "
                    f"(shard {record.shard_id!r}); semantic weight must be identical"
                )

        if record.shard_id is not None:
            samples[sid].shards.add(record.shard_id)

        if record.role is Role.ANCHOR:
            if row.anchor is None:
                row.anchor = sid
            elif row.anchor != sid:
                raise AlignmentError(
                    f"row {record.row_id!r} has conflicting anchor samples "
                    f"{row.anchor!r} and {sid!r}; records must align by row_id"
                )
        elif record.role is Role.POSITIVE:
            if row.positive is None:
                row.positive = sid
            elif row.positive != sid:
                raise AlignmentError(
                    f"row {record.row_id!r} has conflicting positive samples "
                    f"{row.positive!r} and {sid!r}"
                )
        elif record.role is Role.NEGATIVE:
            previous = row.negatives.get(sid, 0)
            row.negatives[sid] = previous + 1
            if previous > 0:
                deduplicated_negatives += 1
        else:  # pragma: no cover - Role is a closed enum
            raise MergeError(f"unknown role {record.role!r}")

    row_ids = sorted(rows, key=id_sort_key)
    sample_ids = sorted(samples, key=id_sort_key)
    row_to_index = {rid: i for i, rid in enumerate(row_ids)}
    sample_to_index = {sid: i for i, sid in enumerate(sample_ids)}

    missing = [rid for rid in row_ids if rows[rid].anchor is None or rows[rid].positive is None]
    if missing:
        raise AlignmentError(f"rows missing anchor/positive records: {missing[:5]}")

    for rid in row_ids:
        slot = rows[rid]
        leaked = [sid for sid in slot.negatives if sid == slot.anchor or sid == slot.positive]
        if leaked:
            raise NegativeLeakError(
                f"row {rid!r} has negative sample(s) {leaked!r} equal to its "
                "anchor/positive; negative leakage is a hard failure"
            )

    reference_feature = next((entry.feature for entry in samples.values() if entry.feature is not None), None)
    if reference_feature is None:
        raise MergeError(
            "no feature vectors found in records or feature_table; the contrastive "
            "loss needs one canonical feature per sample_id"
        )
    dim = int(reference_feature.shape[0])
    device = reference_feature.device
    dtype = reference_feature.dtype
    embeddings = torch.empty(len(sample_ids), dim, device=device, dtype=dtype)
    weights = torch.empty(len(sample_ids), device=device, dtype=torch.float32)

    cross_shard_samples = 0
    for sid in sample_ids:
        idx = sample_to_index[sid]
        entry = samples[sid]
        if entry.feature is None:
            raise MergeError(f"sample {sid!r} has no feature vector")
        if entry.feature.shape[0] != dim:
            raise ConsistencyError(f"sample {sid!r} feature dim {entry.feature.shape[0]} != {dim}")
        embeddings[idx] = entry.feature.to(device=device, dtype=dtype)
        weights[idx] = entry.weight
        if len(entry.shards) >= 2:
            cross_shard_samples += 1

    anchor_idx = torch.empty(len(row_ids), dtype=torch.long)
    positive_idx = torch.empty(len(row_ids), dtype=torch.long)
    per_row_negatives: list[list[int]] = []
    for r, rid in enumerate(row_ids):
        slot = rows[rid]
        anchor_idx[r] = sample_to_index[slot.anchor]  # type: ignore[arg-type]
        positive_idx[r] = sample_to_index[slot.positive]  # type: ignore[arg-type]
        neg_ids = sorted(slot.negatives, key=id_sort_key)
        per_row_negatives.append([sample_to_index[sid] for sid in neg_ids])

    max_neg = max((len(negs) for negs in per_row_negatives), default=0)
    if max_neg == 0:
        raise AlignmentError("every row must have at least one negative sample")
    negative_idx = torch.zeros(len(row_ids), max_neg, dtype=torch.long)
    negative_mask = torch.zeros(len(row_ids), max_neg, dtype=torch.bool)
    negative_counts = torch.empty(len(row_ids), dtype=torch.long)
    for r, negs in enumerate(per_row_negatives):
        negative_counts[r] = len(negs)
        for j, idx in enumerate(negs):
            negative_idx[r, j] = idx
            negative_mask[r, j] = True

    stats = MergeStats(
        records=len(records),
        rows=len(row_ids),
        unique_samples=len(sample_ids),
        duplicate_candidate_copies=len(records) - len(sample_ids),
        deduplicated_negatives=deduplicated_negatives,
        cross_shard_samples=cross_shard_samples,
    )
    return MergedBatch(
        row_ids=row_ids,
        sample_ids=sample_ids,
        row_to_index=row_to_index,
        sample_to_index=sample_to_index,
        embeddings=embeddings,
        weights=weights,
        anchor_idx=anchor_idx,
        positive_idx=positive_idx,
        negative_idx=negative_idx,
        negative_mask=negative_mask,
        negative_counts=negative_counts,
        stats=stats,
        shard_ids=sorted(shard_ids, key=id_sort_key),
    )
