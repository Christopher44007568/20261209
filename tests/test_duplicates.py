"""Duplicate / cross-shard invariants called out as hard requirements.

* the same negative sample from several shards keeps one canonical semantic
  weight and one slot;
* adding more duplicate copies must not change loss, gradients or the modeled
  peak-memory curve;
* no row ever sees another row's samples or a repeated candidate slot.
"""

import copy

import pytest
import torch

from mini_shard_clr import (
    Role,
    Shard,
    ShardRecord,
    chunked_contrastive_loss,
    make_synthetic_shards,
    merge_shards,
    model_peak_memory,
    serial_contrastive_loss,
)
from mini_shard_clr.loss import grad_relative_error


def _duplicate_every_negative_record(shards, extra_copies, seed=0):
    """Return new shards where every NEGATIVE record gets ``extra_copies``
    additional identical copies placed into fresh shard ids."""

    out = []
    next_shard = max(s.shard_id for s in shards) + 1
    for shard in shards:
        out.append(Shard(shard_id=shard.shard_id, records=list(shard.records)))
    for copy_index in range(extra_copies):
        new_records = []
        for shard in shards:
            for record in shard.records:
                if record.role is Role.NEGATIVE:
                    new_records.append(
                        ShardRecord(
                            row_id=record.row_id,
                            sample_id=record.sample_id,
                            role=Role.NEGATIVE,
                            feature=record.feature,
                            weight=record.weight,
                            shard_id=next_shard + copy_index,
                        )
                    )
        out.append(Shard(shard_id=next_shard + copy_index, records=new_records))
    return out


def test_duplicate_multiplicity_does_not_change_batch_or_gradients():
    torch.set_num_threads(2)
    data = make_synthetic_shards(
        rows=48, dim=16, negatives_per_row=6, shards=4, duplicate_every=2, seed=41
    )
    base = merge_shards(data.shards)
    base_ledger = model_peak_memory(base, chunk_size=8)
    negative_record_count = sum(
        1 for shard in data.shards for record in shard.records if record.role is Role.NEGATIVE
    )

    for extra in (1, 3, 6):
        noisy_shards = _duplicate_every_negative_record(data.shards, extra)
        noisy = merge_shards(noisy_shards)

        # Canonical alignment is identical regardless of duplicate multiplicity.
        assert noisy.sample_ids == base.sample_ids
        assert noisy.row_ids == base.row_ids
        assert torch.equal(noisy.embeddings, base.embeddings)
        assert torch.equal(noisy.weights, base.weights)
        assert torch.equal(noisy.negative_idx, base.negative_idx)
        assert noisy.stats.unique_samples == base.stats.unique_samples
        assert noisy.stats.rows == base.stats.rows
        # All extra copies are absorbed as redundant per-row slot copies.
        expected_removed = base.stats.deduplicated_negatives + extra * negative_record_count
        assert noisy.stats.deduplicated_negatives == expected_removed

        ledger = model_peak_memory(noisy, chunk_size=8)
        assert ledger.serial_peak_bytes == base_ledger.serial_peak_bytes
        assert ledger.batched_peak_bytes == base_ledger.batched_peak_bytes

        emb_a = base.embeddings.clone().requires_grad_(True)
        emb_b = noisy.embeddings.clone().requires_grad_(True)
        loss_a = chunked_contrastive_loss(base, emb_a, 0.07, 8)
        loss_a.backward()
        loss_b = chunked_contrastive_loss(noisy, emb_b, 0.07, 8)
        loss_b.backward()
        assert abs(float(loss_a.detach()) - float(loss_b.detach())) < 1e-12
        assert grad_relative_error(emb_a.grad, emb_b.grad) < 1e-12


def test_same_negative_from_three_shards_uses_one_weight():
    vec = torch.randn(12, generator=torch.Generator().manual_seed(3))
    shards = [
        Shard(0, [
            ShardRecord(0, "q0", Role.ANCHOR, torch.randn(12), weight=1.0),
            ShardRecord(0, "p0", Role.POSITIVE, torch.randn(12), weight=1.0),
            ShardRecord(0, "shared-neg", Role.NEGATIVE, vec, weight=0.83, shard_id=0),
        ]),
        Shard(1, [
            ShardRecord(0, "shared-neg", Role.NEGATIVE, vec.clone(), weight=0.83, shard_id=1),
        ]),
        Shard(2, [
            ShardRecord(0, "shared-neg", Role.NEGATIVE, vec.clone(), weight=0.83, shard_id=2),
            ShardRecord(0, "n-other", Role.NEGATIVE, torch.randn(12), weight=1.4, shard_id=2),
        ]),
    ]
    batch = merge_shards(shards)
    sid = batch.sample_to_index["shared-neg"]
    assert batch.stats.cross_shard_samples == 1
    assert float(batch.weights[sid]) == pytest.approx(0.83)
    row_neg = batch.negative_idx[0][batch.negative_mask[0]].tolist()
    assert row_neg.count(sid) == 1  # exactly one slot, not three
    assert batch.stats.deduplicated_negatives == 2


def test_cross_row_samples_never_mix():
    data = make_synthetic_shards(rows=80, dim=12, negatives_per_row=8, shards=6, seed=55)
    batch = merge_shards(data.shards)
    truth_neg = data.negative_ids
    for r in range(batch.num_rows):
        aligned = {
            batch.sample_ids[int(batch.negative_idx[r, j])]
            for j in range(batch.max_negatives)
            if bool(batch.negative_mask[r, j])
        }
        assert aligned == set(int(x) for x in truth_neg[r].tolist())
        assert batch.sample_ids[int(batch.anchor_idx[r])] == data.anchor_ids[r]
        assert batch.sample_ids[int(batch.positive_idx[r])] == data.positive_ids[r]


def test_copying_shards_does_not_mutate_originals():
    data = make_synthetic_shards(rows=16, dim=8, negatives_per_row=4, shards=2, seed=1)
    snapshot = copy.deepcopy([(s.shard_id, len(s.records)) for s in data.shards])
    _ = merge_shards(data.shards)
    assert [(s.shard_id, len(s.records)) for s in data.shards] == snapshot
