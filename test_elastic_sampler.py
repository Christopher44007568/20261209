"""Tests for the elastic distributed sampler.

Run with: python3 -m unittest test_elastic_sampler -v
"""

import time
import unittest

from elastic_sampler import (
    ElasticDistributedSampler,
    FeistelPermutation,
    SamplerCheckpoint,
)


def consume_chunks(sampler, epoch, num_workers, take_per_rank, checkpoint=None):
    """Simulate workers each consuming their next ``take_per_rank[i]``
    unconsumed chunks.

    Returns ``(consumed_indices, recorded_counts)`` where a recorded count
    is how far the worker advanced in its own chunk sequence (including
    chunks it skipped because a previous checkpoint already covered them).
    That is exactly what a real worker reports to ``SamplerCheckpoint.record``.
    """
    active = checkpoint if checkpoint is not None and checkpoint.epoch == epoch else None
    consumed = []
    recorded = []
    for rank, take in enumerate(take_per_rank):
        taken = 0
        last_position = -1
        chunk_id = rank
        while taken < take and chunk_id < sampler.num_chunks:
            if active is None or chunk_id not in active:
                consumed.extend(sampler.chunk_indices(epoch, chunk_id))
                taken += 1
                last_position = (chunk_id - rank) // num_workers
            chunk_id += num_workers
        recorded.append(last_position + 1)
    return consumed, recorded


def resume_all(sampler, epoch, num_workers, checkpoint):
    """Collect remaining indices for all ranks after resuming."""
    resumed = []
    for rank in range(num_workers):
        resumed.extend(sampler.iter_indices(epoch, num_workers, rank, checkpoint))
    return resumed


class TestFeistelPermutation(unittest.TestCase):
    def test_bijective_for_many_sizes(self):
        for size in [1, 2, 3, 5, 16, 17, 100, 999, 4096, 10007]:
            perm = FeistelPermutation(size, seed=42, epoch=0)
            image = [perm.map(i) for i in range(size)]
            self.assertEqual(sorted(image), list(range(size)), f"size={size}")

    def test_deterministic_and_epoch_dependent(self):
        args = dict(size=1000, seed=7)
        a = FeistelPermutation(epoch=0, **args)
        b = FeistelPermutation(epoch=0, **args)
        c = FeistelPermutation(epoch=1, **args)
        self.assertEqual([a.map(i) for i in range(1000)],
                         [b.map(i) for i in range(1000)])
        self.assertNotEqual([a.map(i) for i in range(1000)],
                            [c.map(i) for i in range(1000)])


class TestCoverageAndOrder(unittest.TestCase):
    def test_full_coverage_no_duplicates(self):
        for size, workers, chunk_size in [
            (1, 1, 1), (10, 3, 1), (1000, 4, 7), (10007, 8, 13),
            (5000, 16, 32), (999, 5, 100),
        ]:
            sampler = ElasticDistributedSampler(size, seed=1, chunk_size=chunk_size)
            seen = []
            for rank in range(workers):
                seen.extend(sampler.iter_indices(0, workers, rank))
            self.assertEqual(len(seen), size, (size, workers, chunk_size))
            self.assertEqual(set(seen), set(range(size)))

    def test_order_reproduces_100_percent(self):
        sampler = ElasticDistributedSampler(5000, seed=3, chunk_size=8)
        first = [list(sampler.iter_indices(2, 4, r)) for r in range(4)]
        second = [list(sampler.iter_indices(2, 4, r)) for r in range(4)]
        self.assertEqual(first, second)

    def test_global_stream_independent_of_worker_count(self):
        sampler = ElasticDistributedSampler(2000, seed=5, chunk_size=4)
        stream = [i for c in range(sampler.num_chunks)
                  for i in sampler.chunk_indices(0, c)]
        for workers in (1, 2, 3, 7):
            seen = []
            for rank in range(workers):
                seen.extend(sampler.iter_indices(0, workers, rank))
            self.assertEqual(sorted(seen), sorted(stream))
            self.assertEqual(len(seen), len(stream))


class TestResume(unittest.TestCase):
    def test_resume_same_workers_matches_uninterrupted(self):
        size, workers, chunk_size = 3000, 4, 5
        sampler = ElasticDistributedSampler(size, seed=11, chunk_size=chunk_size)
        uninterrupted = [list(sampler.iter_indices(0, workers, r))
                         for r in range(workers)]

        counts = [3, 0, 5, 2]  # workers progress at different speeds
        checkpoint = SamplerCheckpoint.record(0, workers, counts)
        for rank in range(workers):
            prefix_len = counts[rank] * chunk_size
            prefix = uninterrupted[rank][:prefix_len]
            rest = list(sampler.iter_indices(0, workers, rank, checkpoint))
            self.assertEqual(prefix + rest, uninterrupted[rank])

    def test_resize_preserves_sample_set(self):
        size, chunk_size = 4096, 4
        sampler = ElasticDistributedSampler(size, seed=13, chunk_size=chunk_size)
        full = set(range(size))
        # Interrupt under several worker counts, resume under different ones,
        # including new < old and new > old.
        for old_w, new_w in [(2, 3), (4, 2), (3, 8), (8, 1), (1, 6), (5, 5)]:
            take = [(i * 7 + 3) % 11 for i in range(old_w)]
            consumed, recorded = consume_chunks(sampler, 0, old_w, take)
            checkpoint = SamplerCheckpoint.record(0, old_w, recorded)
            resumed = resume_all(sampler, 0, new_w, checkpoint)
            total = consumed + resumed
            self.assertEqual(len(total), size, (old_w, new_w))
            self.assertEqual(set(total), full, (old_w, new_w))

    def test_chained_resizes_with_checkpoint_merging(self):
        size, chunk_size = 2000, 2
        sampler = ElasticDistributedSampler(size, seed=17, chunk_size=chunk_size)
        epoch = 3
        consumed = []
        checkpoint = None
        for workers, take in [(2, [4, 1]), (5, [2, 0, 3, 1, 2]), (3, [1, 0, 2])]:
            got, recorded = consume_chunks(sampler, epoch, workers, take, checkpoint)
            consumed.extend(got)
            checkpoint = SamplerCheckpoint.record(epoch, workers, recorded, checkpoint)
        self.assertEqual(len(checkpoint.segments), 3)
        resumed = resume_all(sampler, epoch, 6, checkpoint)
        total = consumed + resumed
        self.assertEqual(len(total), size)
        self.assertEqual(set(total), set(range(size)))

    def test_same_worker_count_merges_into_one_segment(self):
        ckpt = SamplerCheckpoint.record(0, 4, [1, 2, 0, 3])
        ckpt = SamplerCheckpoint.record(0, 4, [2, 2, 1, 3], previous=ckpt)
        self.assertEqual(len(ckpt.segments), 1)
        self.assertEqual(ckpt.segments[0], (4, [2, 2, 1, 3]))

    def test_stale_epoch_checkpoint_ignored(self):
        sampler = ElasticDistributedSampler(500, seed=19, chunk_size=3)
        ckpt = SamplerCheckpoint.record(0, 2, [10, 10])
        fresh = list(sampler.iter_indices(1, 2, 0, ckpt))
        expected = list(sampler.iter_indices(1, 2, 0))
        self.assertEqual(fresh, expected)

    def test_checkpoint_serialization_roundtrip(self):
        ckpt = SamplerCheckpoint.record(1, 3, [5, 0, 2])
        ckpt = SamplerCheckpoint.record(1, 7, [1, 0, 0, 4, 2, 0, 1], previous=ckpt)
        restored = SamplerCheckpoint.from_dict(ckpt.to_dict())
        self.assertEqual(restored, ckpt)
        for chunk_id in range(200):
            self.assertEqual(chunk_id in restored, chunk_id in ckpt)

    def test_fuzz_random_resize_histories(self):
        import random

        rng = random.Random(20261209)
        for trial in range(200):
            size = rng.randint(1, 3000)
            chunk_size = rng.randint(1, 17)
            sampler = ElasticDistributedSampler(size, seed=trial, chunk_size=chunk_size)
            epoch = rng.randint(0, 5)
            consumed = []
            checkpoint = None
            for _ in range(rng.randint(1, 4)):  # resize history
                workers = rng.randint(1, 9)
                take = [rng.randint(0, 6) for _ in range(workers)]
                got, recorded = consume_chunks(sampler, epoch, workers, take, checkpoint)
                consumed.extend(got)
                checkpoint = SamplerCheckpoint.record(epoch, workers, recorded, checkpoint)
            final_workers = rng.randint(1, 9)
            resumed = resume_all(sampler, epoch, final_workers, checkpoint)
            total = consumed + resumed
            self.assertEqual(len(total), size, f"trial={trial}")
            self.assertEqual(set(total), set(range(size)), f"trial={trial}")


class TestPreparationTime(unittest.TestCase):
    """Preparation must stay below 150 ms even for large datasets."""

    SIZE = 10_000_000
    CHUNK = 256
    BUDGET_S = 0.150

    def test_cold_start_preparation(self):
        start = time.perf_counter()
        sampler = ElasticDistributedSampler(self.SIZE, seed=23, chunk_size=self.CHUNK)
        first = next(sampler.iter_indices(0, num_workers=8, rank=0))
        elapsed = time.perf_counter() - start
        self.assertTrue(0 <= first < self.SIZE)
        self.assertLess(elapsed, self.BUDGET_S, f"cold start took {elapsed*1e3:.1f} ms")

    def test_epoch_switch_preparation(self):
        sampler = ElasticDistributedSampler(self.SIZE, seed=29, chunk_size=self.CHUNK)
        next(sampler.iter_indices(0, 8, 0))  # warm up epoch 0
        start = time.perf_counter()
        first = next(sampler.iter_indices(1, num_workers=8, rank=0))
        elapsed = time.perf_counter() - start
        self.assertTrue(0 <= first < self.SIZE)
        self.assertLess(elapsed, self.BUDGET_S, f"epoch switch took {elapsed*1e3:.1f} ms")

    def test_resume_preparation_with_resize(self):
        sampler = ElasticDistributedSampler(self.SIZE, seed=31, chunk_size=self.CHUNK)
        num_chunks = sampler.num_chunks
        old_workers = 4
        # 90% of chunks consumed under the old worker count.
        counts = [int(num_chunks * 0.9 / old_workers)] * old_workers
        checkpoint = SamplerCheckpoint.record(0, old_workers, counts)
        start = time.perf_counter()
        heads = []
        for rank in range(16):  # resume with a different worker count
            heads.append(next(sampler.iter_indices(0, 16, rank, checkpoint)))
        elapsed = time.perf_counter() - start
        self.assertEqual(len(heads), 16)
        self.assertLess(elapsed, self.BUDGET_S, f"resume took {elapsed*1e3:.1f} ms")

    def test_resume_preparation_multi_segment(self):
        sampler = ElasticDistributedSampler(self.SIZE, seed=37, chunk_size=self.CHUNK)
        num_chunks = sampler.num_chunks
        checkpoint = None
        for workers in (2, 8, 5):
            counts = [int(num_chunks * 0.2 / workers)] * workers
            checkpoint = SamplerCheckpoint.record(0, workers, counts, checkpoint)
        start = time.perf_counter()
        heads = [next(sampler.iter_indices(0, 6, rank, checkpoint)) for rank in range(6)]
        elapsed = time.perf_counter() - start
        self.assertEqual(len(heads), 6)
        self.assertLess(elapsed, self.BUDGET_S, f"multi-segment resume took {elapsed*1e3:.1f} ms")


if __name__ == "__main__":
    unittest.main()
