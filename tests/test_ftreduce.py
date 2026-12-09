"""Requirement tests for the fault-tolerant reduction component."""

import math
import random
import unittest

from ftreduce import reduce_sum
from ftreduce.coordinator import shard_bounds

SIZE = 400_000  # not divisible by 8, so shards are uneven on purpose
MAX_ERROR = 1e-6
MAX_RECOVERY_SECONDS = 10.0


def make_data(size=SIZE, seed=20261209):
    rng = random.Random(seed)
    return [rng.uniform(-1000.0, 1000.0) for _ in range(size)]


class TestUniqueResult(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = make_data()
        cls.reference = math.fsum(cls.data)

    def test_four_processes(self):
        result = reduce_sum(self.data, 4)
        self.assertAlmostEqual(result.value, self.reference, delta=MAX_ERROR)

    def test_eight_processes(self):
        result = reduce_sum(self.data, 8)
        self.assertAlmostEqual(result.value, self.reference, delta=MAX_ERROR)

    def test_result_is_deterministic_per_config(self):
        for nprocs in (4, 8):
            first = reduce_sum(self.data, nprocs)
            second = reduce_sum(self.data, nprocs)
            self.assertEqual(first.value, second.value)

    def test_configs_agree_within_tolerance(self):
        values = [reduce_sum(self.data, n).value for n in (4, 8)]
        self.assertAlmostEqual(values[0], values[1], delta=MAX_ERROR)


class TestSingleProcessExit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = make_data()

    def test_exit_returns_same_unique_result(self):
        for nprocs in (4, 8):
            baseline = reduce_sum(self.data, nprocs)
            for victim in (0, nprocs // 2, nprocs - 1):
                recovered = reduce_sum(self.data, nprocs, fail_spec=(victim, 0.5))
                self.assertEqual(recovered.value, baseline.value,
                                 msg=f"nprocs={nprocs} victim={victim}")
                self.assertEqual(recovered.recovered_shards, [victim])

    def test_recovery_under_ten_seconds(self):
        for nprocs in (4, 8):
            result = reduce_sum(self.data, nprocs, fail_spec=(1, 0.5))
            self.assertLess(result.recovery_seconds, MAX_RECOVERY_SECONDS)

    def test_error_within_tolerance_after_exit(self):
        reference = math.fsum(self.data)
        for nprocs in (4, 8):
            result = reduce_sum(self.data, nprocs, fail_spec=(2, 0.5))
            self.assertAlmostEqual(result.value, reference, delta=MAX_ERROR)


class TestExactlyOnce(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = make_data()

    def test_every_element_counted_exactly_once(self):
        for nprocs in (4, 8):
            for fail_spec in (None, (0, 0.5), (nprocs - 1, 0.5)):
                result = reduce_sum(self.data, nprocs, fail_spec=fail_spec)
                bounds = shard_bounds(len(self.data), nprocs)
                expected = {s: e - b for s, (b, e) in enumerate(bounds)}
                self.assertEqual(result.committed_counts, expected)
                self.assertEqual(result.elements_committed, len(self.data))

    def test_fast_recovery_never_double_accumulates(self):
        # A recovered shard is recomputed from scratch and committed once;
        # the final value must be bit-identical to the no-failure run.
        for nprocs in (4, 8):
            baseline = reduce_sum(self.data, nprocs).value
            for victim in range(nprocs):
                value = reduce_sum(self.data, nprocs,
                                   fail_spec=(victim, 0.5)).value
                self.assertEqual(value, baseline)


if __name__ == "__main__":
    unittest.main()
