import random

import pytest
import torch

from mini_shard_clr import (
    AlignmentError,
    ConsistencyError,
    NegativeLeakError,
    Role,
    Shard,
    ShardRecord,
    make_synthetic_shards,
    merge_shards,
)


def test_default_contract_stats_match_reference_artifact():
    data = make_synthetic_shards()
    batch = merge_shards(data.shards)
    assert batch.stats.as_dict() == {
        "records": 9387,
        "rows": 512,
        "unique_samples": 2048,
        "duplicate_candidate_copies": 7339,
        "deduplicated_negatives": 171,
        "cross_shard_samples": batch.stats.cross_shard_samples,
    }
    # Nearly all 1024 shared-pool negatives are reported from >=2 shards.
    assert 1000 <= batch.stats.cross_shard_samples <= 1024
    assert batch.num_rows == 512
    assert batch.max_negatives == 16
    assert batch.dim == 96


def test_small_generator_count_formula():
    rows, k, shards, dup_every = 20, 4, 3, 2
    data = make_synthetic_shards(
        rows=rows, dim=8, negatives_per_row=k, shards=shards,
        duplicate_every=dup_every, seed=5,
    )
    duplicate_rows = [r for r in range(rows) if r % dup_every == 0]
    expected_records = 2 * rows + rows * k + len(duplicate_rows)
    assert sum(len(s) for s in data.shards) == expected_records
    batch = merge_shards(data.shards)
    assert batch.stats.records == expected_records
    assert batch.stats.deduplicated_negatives == len(duplicate_rows)
    assert batch.stats.rows == rows


def test_arrival_order_is_irrelevant():
    data = make_synthetic_shards(rows=40, dim=12, negatives_per_row=5, shards=4, seed=31)
    original = merge_shards(data.shards)

    rng = random.Random(99)
    shuffled_shards = []
    for shard in data.shards:
        records = list(shard.records)
        rng.shuffle(records)
        shuffled_shards.append(Shard(shard_id=shard.shard_id, records=records))
    rng.shuffle(shuffled_shards)
    reversed_records_shards = [
        Shard(shard_id=s.shard_id, records=list(reversed(s.records))) for s in shuffled_shards
    ]
    permuted = merge_shards(reversed_records_shards)

    assert permuted.row_ids == original.row_ids
    assert permuted.sample_ids == original.sample_ids
    assert torch.equal(permuted.embeddings, original.embeddings)
    assert torch.equal(permuted.weights, original.weights)
    assert torch.equal(permuted.anchor_idx, original.anchor_idx)
    assert torch.equal(permuted.positive_idx, original.positive_idx)
    assert torch.equal(permuted.negative_idx, original.negative_idx)
    assert torch.equal(permuted.negative_mask, original.negative_mask)
    assert permuted.stats.as_dict() == original.stats.as_dict()


def test_alignment_matches_ground_truth_by_id_not_position():
    data = make_synthetic_shards(rows=64, dim=16, negatives_per_row=8, shards=5, seed=77)
    batch = merge_shards(data.shards)
    id_to_idx = batch.sample_to_index
    for r, row_id in enumerate(batch.row_ids):
        assert row_id == data.row_ids[r]
        assert batch.sample_ids[int(batch.anchor_idx[r])] == data.anchor_ids[r]
        assert batch.sample_ids[int(batch.positive_idx[r])] == data.positive_ids[r]
        got_neg = {
            batch.sample_ids[int(batch.negative_idx[r, j])]
            for j in range(batch.max_negatives)
            if bool(batch.negative_mask[r, j])
        }
        assert got_neg == set(int(x) for x in data.negative_ids[r].tolist())
        assert len(got_neg) == data.config["negatives_per_row"]
        # No duplicate slot inside a row.
        real = batch.negative_idx[r][batch.negative_mask[r]]
        assert len(set(real.tolist())) == int(batch.negative_counts[r])


def test_string_ids_and_explicit_features():
    feat = {
        "a": torch.tensor([1.0, 0.0]),
        "p": torch.tensor([0.9, 0.1]),
        "n1": torch.tensor([0.0, 1.0]),
        "n2": torch.tensor([-1.0, 0.0]),
    }
    shard0 = Shard(
        "s0",
        [
            ShardRecord("row-x", "n1", Role.NEGATIVE, feat["n1"], weight=2.0, shard_id="s0"),
            ShardRecord("row-x", "a", Role.ANCHOR, feat["a"], shard_id="s0"),
        ],
    )
    shard1 = Shard(
        "s1",
        [
            ShardRecord("row-x", "n2", Role.NEGATIVE, feat["n2"], weight=0.5, shard_id="s1"),
            ShardRecord("row-x", "p", Role.POSITIVE, feat["p"], weight=1.0, shard_id="s1"),
            # Same negative sample arriving again from another shard: identical
            # feature and semantic weight -> one canonical entry/slot.
            ShardRecord("row-x", "n1", Role.NEGATIVE, feat["n1"].clone(), weight=2.0, shard_id="s1"),
        ],
    )
    batch = merge_shards([shard1, shard0])  # shard order deliberately reversed
    assert batch.row_ids == ["row-x"]
    assert batch.sample_ids == ["a", "n1", "n2", "p"]  # deterministic string sort
    assert batch.stats.deduplicated_negatives == 1
    assert batch.stats.unique_samples == 4
    n1_idx = batch.sample_to_index["n1"]
    assert torch.equal(batch.embeddings[n1_idx], feat["n1"])
    assert float(batch.weights[n1_idx]) == pytest.approx(2.0)
    neg_ids = batch.candidate_ids_by_row(0)[1:]
    assert set(neg_ids) == {"n1", "n2"}
    assert batch.stats.cross_shard_samples == 1


def test_conflicting_weight_is_hard_failure():
    base = torch.randn(4)
    shards = [
        Shard("s0", [ShardRecord(0, "n", Role.NEGATIVE, base, weight=1.0)]),
        Shard("s1", [ShardRecord(0, "n", Role.NEGATIVE, base.clone(), weight=1.7)]),
    ]
    with pytest.raises(ConsistencyError, match="semantic weight"):
        merge_shards(shards)


def test_conflicting_feature_is_hard_failure():
    shards = [
        Shard("s0", [ShardRecord(0, "n", Role.NEGATIVE, torch.tensor([1.0, 0.0]))]),
        Shard("s1", [ShardRecord(0, "n", Role.NEGATIVE, torch.tensor([0.0, 1.0]))]),
    ]
    with pytest.raises(ConsistencyError, match="conflicting features"):
        merge_shards(shards)


def test_conflicting_anchor_identity_raises():
    shards = [
        Shard("s0", [ShardRecord("r", "a1", Role.ANCHOR, torch.randn(3))]),
        Shard("s1", [ShardRecord("r", "a2", Role.ANCHOR, torch.randn(3))]),
    ]
    with pytest.raises(AlignmentError, match="conflicting anchor"):
        merge_shards(shards)


def test_missing_positive_raises():
    shards = [Shard("s0", [ShardRecord(0, "a", Role.ANCHOR, torch.randn(3)),
                           ShardRecord(0, "n", Role.NEGATIVE, torch.randn(3))])]
    with pytest.raises(AlignmentError, match="missing anchor/positive"):
        merge_shards(shards)


def test_empty_stream_raises():
    with pytest.raises(Exception):
        merge_shards([Shard("s0", [])])


def test_negative_leakage_raises():
    vec = torch.tensor([1.0, 0.0])
    shards = [
        Shard("s0", [
            ShardRecord(0, "a", Role.ANCHOR, vec),
            ShardRecord(0, "p", Role.POSITIVE, torch.tensor([0.9, 0.1])),
            ShardRecord(0, "a", Role.NEGATIVE, vec.clone()),  # anchor used as negative
            ShardRecord(0, "n", Role.NEGATIVE, torch.tensor([0.0, 1.0])),
        ])
    ]
    with pytest.raises(NegativeLeakError, match="negative leakage"):
        merge_shards(shards)


def test_feature_table_fallback_and_weight_table():
    table = {"n": torch.tensor([1.0, 2.0])}
    shards = [Shard("s0", [
        ShardRecord(0, "a", Role.ANCHOR, torch.tensor([1.0, 0.0])),
        ShardRecord(0, "p", Role.POSITIVE, torch.tensor([0.0, 1.0])),
        ShardRecord(0, "n", Role.NEGATIVE, None, weight=1.0),
    ])]
    batch = merge_shards(shards, feature_table=table, weight_table={"n": 0.42})
    assert torch.equal(batch.embeddings[batch.sample_to_index["n"]], table["n"])
    assert float(batch.weights[batch.sample_to_index["n"]]) == pytest.approx(0.42)
