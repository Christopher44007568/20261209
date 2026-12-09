"""Correctness, reproducibility and inclusion-frequency tests."""

import unittest
from collections import Counter

from reservoir_sampling import ReservoirSampler, BaselineReservoirSampler


def chunked(stream, chunk_sizes):
    """Split ``stream`` into chunks with the given sizes (last may be short)."""
    chunks = []
    offset = 0
    for size in chunk_sizes:
        chunks.append(stream[offset:offset + size])
        offset += size
    return chunks


def run_sampler(sampler_cls, stream, k, seed, chunk_sizes):
    sampler = sampler_cls(k, seed)
    for chunk in chunked(stream, chunk_sizes):
        sampler.add_many(chunk)
    return sampler.sample(), sampler.seen


CHUNK_SHAPES = [
    [1000],
    [1] * 1000,
    [7, 13, 1, 64, 255, 3, 128, 529],
    [333, 333, 334],
    [500, 1, 1, 498],
]


class ReproducibilityTests(unittest.TestCase):
    def test_chunk_shape_does_not_change_sample(self):
        stream = list(range(1000))
        for k in (1, 5, 50, 500):
            reference = None
            for shape in CHUNK_SHAPES:
                sample, seen = run_sampler(
                    ReservoirSampler, stream, k, 20261209, shape
                )
                self.assertEqual(seen, 1000)
                self.assertEqual(len(sample), k)
                if reference is None:
                    reference = sample
                else:
                    self.assertEqual(sample, reference)

    def test_iterable_path_matches_sequence_path(self):
        stream = list(range(500))
        seq_sampler = ReservoirSampler(20, 42)
        for chunk in chunked(stream, [37, 88, 200, 175]):
            seq_sampler.add_many(chunk)

        gen_sampler = ReservoirSampler(20, 42)

        def gen():
            for value in stream:
                yield value

        gen_sampler.add_many(gen())
        self.assertEqual(gen_sampler.sample(), seq_sampler.sample())

    def test_fixed_seed_is_reproducible(self):
        first, _ = run_sampler(
            ReservoirSampler, list(range(300)), 10, 7, [100, 100, 100]
        )
        second, _ = run_sampler(
            ReservoirSampler, list(range(300)), 10, 7, [1, 1, 298]
        )
        self.assertEqual(first, second)

    def test_baseline_is_also_chunk_invariant(self):
        stream = list(range(400))
        reference = None
        for shape in ([400], [1] * 400, [123, 77, 200]):
            sample, _ = run_sampler(
                BaselineReservoirSampler, stream, 15, 99, shape
            )
            if reference is None:
                reference = sample
            else:
                self.assertEqual(sample, reference)


class UniformityTests(unittest.TestCase):
    def assert_inclusion_frequency_within_one_percent(self, sampler_cls):
        n, k, runs = 20, 5, 300_000
        expected_rate = k / n
        counts = Counter()
        for run in range(runs):
            sample, seen = run_sampler(
                sampler_cls, list(range(n)), k, 1000 + run, [3, 7, 5, 5]
            )
            self.assertEqual(seen, n)
            self.assertEqual(len(set(sample)), k)
            counts.update(sample)
        for value in range(n):
            observed = counts[value] / runs
            relative_error = abs(observed - expected_rate) / expected_rate
            self.assertLessEqual(
                relative_error, 0.01,
                msg=f"value {value}: rate={observed:.4f} "
                    f"expected={expected_rate:.4f}",
            )

    def test_algorithm_l_inclusion_frequency(self):
        self.assert_inclusion_frequency_within_one_percent(ReservoirSampler)

    def test_baseline_inclusion_frequency(self):
        self.assert_inclusion_frequency_within_one_percent(
            BaselineReservoirSampler
        )

    def test_small_streams_exact_uniformity(self):
        # For n=4, k=2 every unordered pair must appear with probability 1/6.
        runs = 300_000
        pairs = Counter()
        for run in range(runs):
            sample, _ = run_sampler(
                ReservoirSampler, list(range(4)), 2, run, [1, 2, 1]
            )
            pairs[tuple(sorted(sample))] += 1
        self.assertEqual(len(pairs), 6)
        for pair, count in pairs.items():
            relative_error = abs(count / runs - 1 / 6) / (1 / 6)
            self.assertLessEqual(relative_error, 0.01, msg=str(pair))


class EdgeCaseTests(unittest.TestCase):
    def test_stream_smaller_than_capacity(self):
        sampler = ReservoirSampler(10, seed=1)
        sampler.add_many([1, 2, 3])
        self.assertEqual(sampler.sample(), [1, 2, 3])
        self.assertEqual(sampler.seen, 3)

    def test_stream_equal_to_capacity(self):
        sampler = ReservoirSampler(4, seed=1)
        for chunk in ([0], [1], [2, 3]):
            sampler.add_many(chunk)
        self.assertEqual(sorted(sampler.sample()), [0, 1, 2, 3])

    def test_zero_capacity(self):
        sampler = ReservoirSampler(0, seed=1)
        sampler.add_many(list(range(50)))
        self.assertEqual(sampler.sample(), [])
        self.assertEqual(sampler.seen, 50)

    def test_empty_chunks_and_streams(self):
        sampler = ReservoirSampler(3, seed=1)
        sampler.add_many([])
        sampler.add_many([9])
        sampler.add_many(())
        self.assertEqual(sampler.sample(), [9])

    def test_add_helper_matches_add_many(self):
        one = ReservoirSampler(8, 5)
        for value in range(100):
            one.add(value)
        other, _ = run_sampler(
            ReservoirSampler, list(range(100)), 8, 5, [100]
        )
        self.assertEqual(one.sample(), other)

    def test_invalid_capacity(self):
        with self.assertRaises(ValueError):
            ReservoirSampler(-1, seed=0)

    def test_very_long_stream_does_not_underflow(self):
        # Feeds far more elements than needed to drive the skip weight close
        # to zero; the sampler must keep producing valid swaps.
        sampler = ReservoirSampler(10, seed=3)
        total = 5_000_000
        for start in range(0, total, 100_000):
            sampler.add_many(list(range(start, min(start + 100_000, total))))
        self.assertEqual(sampler.seen, total)
        self.assertEqual(len(sampler.sample()), 10)
        self.assertGreater(sampler._w, 0.0)


if __name__ == "__main__":
    unittest.main()
