"""Deterministic synthetic cross-shard workload.

The generator reproduces the acceptance workload shape used by the benchmark
contract (seed 23, 512 rows, dim 96, 16 negatives/row, 8 shards,
``duplicate_every=3``). Its accounting for the default config is:

* anchor records: ``rows`` (one per row, ID space ``[0, rows)``);
* positive records: ``rows`` (ID space ``[rows, 2*rows)``);
* negative slots: ``rows * negatives_per_row`` drawn from a shared pool of
  ``2*rows`` sample IDs (ID space ``[2*rows, 4*rows)``);
* one extra cross-shard copy of the first negative for every row
  ``r % duplicate_every == 0`` (``ceil(rows / duplicate_every)`` copies).

For the default config this yields 9387 records, 2048 unique samples and
171 redundant per-row negative copies, matching the reference artifact.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Sequence

import torch

from .types import Role, Shard, ShardRecord


@dataclass
class SyntheticData:
    shards: list[Shard]
    embeddings: torch.Tensor
    weights: torch.Tensor
    row_ids: list[int]
    anchor_ids: list[int]
    positive_ids: list[int]
    negative_ids: torch.LongTensor
    duplicate_rows: list[int]
    config: dict[str, object]


def _coprime_step(pool: int, candidates: Sequence[int] = (7, 5, 3, 11, 13, 1)) -> int:
    for step in candidates:
        if math.gcd(step, pool) == 1:
            return step
    return 1


def make_synthetic_shards(
    rows: int = 512,
    dim: int = 96,
    negatives_per_row: int = 16,
    shards: int = 8,
    duplicate_every: int = 3,
    seed: int = 23,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float32,
) -> SyntheticData:
    """Build shuffled, multi-shard records with repeated cross-shard negatives."""

    if rows <= 0 or dim <= 0 or negatives_per_row <= 0 or shards <= 0:
        raise ValueError("rows, dim, negatives_per_row and shards must be positive")
    if duplicate_every < 0:
        raise ValueError("duplicate_every must be >= 0")

    neg_pool_size = 2 * rows
    neg_base = 2 * rows
    num_samples = 2 * rows + neg_pool_size
    if negatives_per_row > neg_pool_size:
        raise ValueError("negatives_per_row cannot exceed the shared negative pool size")
    step = _coprime_step(neg_pool_size)

    feature_gen = torch.Generator(device="cpu").manual_seed(seed)
    weight_gen = torch.Generator(device="cpu").manual_seed(seed + 1009)
    embeddings = torch.randn(num_samples, dim, generator=feature_gen, dtype=dtype)
    weights = (0.75 + 0.5 * torch.rand(num_samples, generator=weight_gen, dtype=torch.float32)).to(dtype)
    embeddings = embeddings.to(device)
    weights = weights.to(device)

    assign_rng = random.Random(seed + 7)
    pattern_rng = random.Random(seed + 19)

    records: list[ShardRecord] = []
    shard_of: list[int] = []
    anchor_ids: list[int] = []
    positive_ids: list[int] = []
    negative_ids = torch.empty(rows, negatives_per_row, dtype=torch.long)
    duplicate_rows: list[int] = []

    def add(record: ShardRecord, shard: int) -> int:
        idx = len(records)
        records.append(record)
        shard_of.append(shard)
        return idx

    for r in range(rows):
        anchor_id = r
        positive_id = rows + r
        anchor_ids.append(anchor_id)
        positive_ids.append(positive_id)

        offset = (r * 131 + seed * 17 + pattern_rng.randrange(0, neg_pool_size)) % neg_pool_size
        neg_ids: list[int] = []
        for j in range(negatives_per_row):
            neg_id = neg_base + (offset + j * step) % neg_pool_size
            neg_ids.append(neg_id)
            negative_ids[r, j] = neg_id

        a_shard = assign_rng.randrange(shards)
        p_shard = assign_rng.randrange(shards)
        add(
            ShardRecord(
                row_id=r,
                sample_id=anchor_id,
                role=Role.ANCHOR,
                feature=embeddings[anchor_id],
                weight=float(weights[anchor_id]),
            ),
            a_shard,
        )
        add(
            ShardRecord(
                row_id=r,
                sample_id=positive_id,
                role=Role.POSITIVE,
                feature=embeddings[positive_id],
                weight=float(weights[positive_id]),
            ),
            p_shard,
        )
        first_neg_shard: int | None = None
        for j, neg_id in enumerate(neg_ids):
            neg_shard = assign_rng.randrange(shards)
            if j == 0:
                first_neg_shard = neg_shard
            add(
                ShardRecord(
                    row_id=r,
                    sample_id=neg_id,
                    role=Role.NEGATIVE,
                    feature=embeddings[neg_id],
                    weight=float(weights[neg_id]),
                ),
                neg_shard,
            )

        if duplicate_every > 0 and r % duplicate_every == 0:
            duplicate_rows.append(r)
            dup_id = neg_ids[0]
            other_shard = (int(first_neg_shard or 0) + 1 + assign_rng.randrange(max(shards - 1, 1))) % shards
            add(
                ShardRecord(
                    row_id=r,
                    sample_id=dup_id,
                    role=Role.NEGATIVE,
                    feature=embeddings[dup_id],
                    weight=float(weights[dup_id]),
                ),
                other_shard,
            )

    buckets: list[list[int]] = [[] for _ in range(shards)]
    for idx, shard in enumerate(shard_of):
        buckets[shard].append(idx)

    shards_out: list[Shard] = []
    for s, indices in enumerate(buckets):
        random.Random(seed + 31 + s).shuffle(indices)
        shard_records = [
            ShardRecord(
                row_id=records[i].row_id,
                sample_id=records[i].sample_id,
                role=records[i].role,
                feature=records[i].feature,
                weight=records[i].weight,
                shard_id=s,
            )
            for i in indices
        ]
        shards_out.append(Shard(shard_id=s, records=shard_records))

    config = {
        "rows": rows,
        "dim": dim,
        "negatives_per_row": negatives_per_row,
        "shards": shards,
        "duplicate_every": duplicate_every,
        "seed": seed,
        "device": str(device),
        "dtype": str(dtype).replace("torch.", ""),
        "neg_pool_size": neg_pool_size,
        "num_samples": num_samples,
    }
    return SyntheticData(
        shards=shards_out,
        embeddings=embeddings.detach(),
        weights=weights.detach(),
        row_ids=list(range(rows)),
        anchor_ids=anchor_ids,
        positive_ids=positive_ids,
        negative_ids=negative_ids,
        duplicate_rows=duplicate_rows,
        config=config,
    )
