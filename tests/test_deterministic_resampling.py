from __future__ import annotations

import math
import sys
import tracemalloc
import unittest

from deterministic_resampling import (
    BootstrapStatus,
    ResamplingError,
    _native,
    bootstrap_ci,
    bootstrap_ci_batch,
)
from deterministic_resampling import core


def values(count: int = 257) -> list[float]:
    return [float((index * 37) % 101) / 7.0 for index in range(count)]


class DeterministicResamplingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        _native.library()

    def test_empty_single_and_empty_batch_statuses(self) -> None:
        empty = bootstrap_ci([], seed=11, resamples=25)
        self.assertEqual(empty.status, BootstrapStatus.EMPTY_SAMPLE)
        self.assertIsNone(empty.lower)
        self.assertIsNone(empty.upper)
        self.assertEqual(empty.interval, None)

        single = bootstrap_ci([4.25], seed=11, resamples=25)
        self.assertEqual(single.status, BootstrapStatus.SINGLE_SAMPLE)
        self.assertEqual(single.interval, (4.25, 4.25))
        self.assertEqual(len(single.sample_indices(0)), 1)

        batch = bootstrap_ci_batch([], seed=11)
        self.assertEqual(batch.status, BootstrapStatus.EMPTY_BATCH)
        self.assertEqual(batch.intervals, ())

    def test_chunking_and_worker_order_are_irrelevant(self) -> None:
        sample = values()
        requested = dict(seed="fixed-seed", resamples=501, confidence=0.91)
        first = bootstrap_ci(
            sample, chunk_size=1, workers=1, **requested
        )
        second = bootstrap_ci(
            sample, chunk_size=31, workers=4, **requested
        )
        third = bootstrap_ci(
            sample, chunk_size=500, workers=8, **requested
        )
        self.assertEqual(first.interval, second.interval)
        self.assertEqual(second.interval, third.interval)
        self.assertEqual(tuple(first.resample_ids), tuple(range(501)))
        self.assertEqual(
            first.sample_indices(17),
            second.sample_indices(17),
        )
        indices = first.sample_indices(17)
        total = 0.0
        for index in indices:
            total += sample[index]
        planned_mean = total / len(sample)
        recomputed = core._python_chunk(
            core._snapshot(sample), 17, 18, first.seed
        )[0]
        self.assertEqual(planned_mean, recomputed)

    def test_single_and_batch_endpoints_match(self) -> None:
        sample = values()
        requested = dict(seed=1234, resamples=401, chunk_size=23, workers=3)
        single = bootstrap_ci(sample, **requested)
        batch = bootstrap_ci_batch(
            [sample, [], [9.0]], sample_ids=["main", "none", "one"], **requested
        )
        self.assertEqual(batch["main"].interval, single.interval)
        self.assertEqual(batch["none"].status, BootstrapStatus.EMPTY_SAMPLE)
        self.assertEqual(batch["one"].interval, (9.0, 9.0))
        self.assertEqual(batch.by_sample_id()["main"].resample_ids, single.resample_ids)

    def test_native_and_python_paths_are_bit_identical(self) -> None:
        sample = values(333)
        requested = dict(seed=99, resamples=503, chunk_size=37, workers=4)
        native_result = bootstrap_ci(sample, **requested)
        cached = _native._LIBRARY
        _native._LIBRARY = False
        try:
            fallback = bootstrap_ci(sample, **requested)
        finally:
            _native._LIBRARY = cached
        self.assertEqual(native_result.interval, fallback.interval)

    def test_disk_spill_matches_explicit_resample_means(self) -> None:
        sample = [float(index % 5) for index in range(9)]
        result = bootstrap_ci(sample, seed=7, resamples=31, chunk_size=4, workers=4)
        snapshot = core._snapshot(sample)
        means = sorted(core._python_chunk(snapshot, item, item + 1, 7)[0] for item in range(31))
        start, stop = core._rank_positions(31, 0.95)
        expected = (
            core._interpolate(means.__getitem__, start),
            core._interpolate(means.__getitem__, stop),
        )
        self.assertEqual(result.interval, expected)
        other = bootstrap_ci(sample, seed=7, resamples=31, chunk_size=16, workers=1)
        self.assertEqual(other.interval, expected)

    def test_repeated_calls_do_not_keep_state(self) -> None:
        sample = values()
        first = bootstrap_ci(sample, seed=12, resamples=211, chunk_size=9, workers=2)
        second = bootstrap_ci(
            [1.0, 2.0], seed=12, resamples=211, chunk_size=7, workers=1
        )
        third = bootstrap_ci(sample, seed=12, resamples=211, chunk_size=9, workers=2)
        self.assertEqual(first.interval, third.interval)
        self.assertNotEqual(first.interval, second.interval)

    def test_invalid_values_and_configuration_are_rejected(self) -> None:
        for bad in ([1.0, math.nan], [1.0, math.inf]):
            with self.assertRaises(ResamplingError):
                bootstrap_ci(bad, seed=1, resamples=10)
        with self.assertRaises(ResamplingError):
            bootstrap_ci([1.0, 2.0], seed=1, resamples=0)
        with self.assertRaises(ResamplingError):
            bootstrap_ci([1.0, 2.0], seed=1, resamples=10, confidence=1.0)
        with self.assertRaises(ResamplingError):
            bootstrap_ci_batch([[1.0], [2.0]], seed=1, sample_ids=[1, 1])

    def test_generation_memory_stays_within_two_sample_copies(self) -> None:
        sample = [float(index % 1009) for index in range(2048)]
        _native.library()
        bootstrap_ci(sample, seed=3, resamples=1024, chunk_size=256, workers=4)
        tracemalloc.start()
        tracemalloc.reset_peak()
        bootstrap_ci(sample, seed=3, resamples=1024, chunk_size=256, workers=4)
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        sample_bytes = sys.getsizeof(sample) + sum(sys.getsizeof(value) for value in sample)
        self.assertLessEqual(peak, sample_bytes * 2)
        self.assertLessEqual((len(sample) * 8 + 1024 * 8), len(sample) * 8 * 2)


if __name__ == "__main__":
    unittest.main()
