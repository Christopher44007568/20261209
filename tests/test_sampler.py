import pytest
import torch

from resumable_training import ResumableSampler


class SizedList:
    def __init__(self, n):
        self.n = n

    def __len__(self):
        return self.n


def test_shuffle_is_deterministic_per_seed():
    sampler_a = ResumableSampler(SizedList(20), seed=7)
    sampler_b = ResumableSampler(SizedList(20), seed=7)
    first_a = [next(iter(sampler_a)) for _ in range(20)]
    first_b = [next(iter(sampler_b)) for _ in range(20)]
    assert first_a == first_b
    assert sorted(first_a) == list(range(20))


def test_epoch_permutation_changes_but_is_reproducible():
    sampler = ResumableSampler(SizedList(12), seed=3)
    iterator = iter(sampler)
    epoch_zero = [next(iterator) for _ in range(12)]
    epoch_one = [next(iterator) for _ in range(12)]
    assert epoch_zero != epoch_one

    fresh = ResumableSampler(SizedList(12), seed=3)
    fresh_iterator = iter(fresh)
    assert [next(fresh_iterator) for _ in range(24)] == epoch_zero + epoch_one


def test_resume_skips_consumed_prefix_without_drift():
    sampler = ResumableSampler(SizedList(30), seed=11)
    iterator = iter(sampler)
    prefix = [next(iterator) for _ in range(7)]

    restored = ResumableSampler(SizedList(30), seed=11)
    restored.load_state_dict(sampler.state_dict())
    resumed = [next(iter(restored)) for _ in range(23)]

    full = ResumableSampler(SizedList(30), seed=11)
    expected = [next(iter(full)) for _ in range(30)]
    assert prefix + resumed == expected


def test_resume_across_epoch_boundary():
    sampler = ResumableSampler(SizedList(10), seed=5)
    iterator = iter(sampler)
    consumed = [next(iterator) for _ in range(13)]

    restored = ResumableSampler(SizedList(10), seed=5)
    restored.load_state_dict(sampler.state_dict())
    resumed = [next(iter(restored)) for _ in range(7)]

    reference = ResumableSampler(SizedList(10), seed=5)
    expected = [next(iter(reference)) for _ in range(20)]
    assert consumed + resumed == expected


def test_sharding_partitions_without_overlap():
    rank_zero = ResumableSampler(SizedList(20), seed=4, rank=0, world_size=2)
    rank_one = ResumableSampler(SizedList(20), seed=4, rank=1, world_size=2)
    items_zero = [next(iter(rank_zero)) for _ in range(10)]
    items_one = [next(iter(rank_one)) for _ in range(10)]
    assert sorted(items_zero + items_one) == list(range(20))


def test_no_shuffle_preserves_order():
    sampler = ResumableSampler(SizedList(8), shuffle=False)
    assert [next(iter(sampler)) for _ in range(8)] == list(range(8))


def test_invalid_state_is_rejected():
    sampler = ResumableSampler(SizedList(8), seed=1)
    state = sampler.state_dict()
    state["offset"] = 99
    with pytest.raises(ValueError):
        sampler.load_state_dict(state)


def test_progress_tracking():
    sampler = ResumableSampler(SizedList(16), seed=2)
    assert sampler.progress() == (0, 16)
    iterator = iter(sampler)
    for _ in range(5):
        next(iterator)
    assert sampler.progress() == (5, 16)
    restored = ResumableSampler(SizedList(16), seed=2)
    restored.load_state_dict(sampler.state_dict())
    assert restored.progress() == (5, 16)
