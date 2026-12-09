from __future__ import annotations

import json
import math
import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from weightedstats import (  # noqa: E402
    WeightedStats,
    WeightedStatsError,
    WeightedSummary,
    relative_error,
)


def make_records(count: int, seed: int = 20261209) -> list[tuple[float, float]]:
    rng = random.Random(seed)
    return [(rng.uniform(-500.0, 500.0), rng.uniform(0.05, 25.0)) for _ in range(count)]


def reference(records: list[tuple[float, float]]) -> dict[str, float]:
    positive = [(x, w) for x, w in records if w > 0.0]
    total_weight = math.fsum(w for _, w in positive)
    mean = math.fsum(x * w for x, w in positive) / total_weight
    variance = math.fsum(w * (x - mean) ** 2 for x, w in positive) / total_weight
    return {
        "total_weight": total_weight,
        "mean": mean,
        "variance": variance,
        "minimum": min(x for x, _ in positive),
        "maximum": max(x for x, _ in positive),
    }


class WeightedStatsCorrectnessTests(unittest.TestCase):
    def test_stream_matches_fsum_reference(self) -> None:
        records = make_records(3000)
        stats = WeightedStats()
        for index, (value, weight) in enumerate(records):
            stats.update(value, weight, update_id=f"u{index}")
        expected = reference(records)
        self.assertLess(relative_error(stats.mean, expected["mean"]), 1e-12)
        self.assertLess(relative_error(stats.variance, expected["variance"]), 1e-12)
        self.assertLess(relative_error(stats.total_weight, expected["total_weight"]), 1e-12)
        self.assertEqual(stats.minimum, expected["minimum"])
        self.assertEqual(stats.maximum, expected["maximum"])

    def test_zero_and_empty_streams(self) -> None:
        empty = WeightedStats()
        self.assertEqual(empty.total_weight, 0.0)
        self.assertIsNone(empty.mean)
        self.assertIsNone(empty.variance)
        self.assertIsNone(empty.minimum)
        self.assertIsNone(empty.maximum)

        only_zeros = WeightedStats()
        only_zeros.update(1.0, 0.0)
        only_zeros.update(2.0, 0.0)
        self.assertIsNone(only_zeros.mean)
        self.assertEqual(only_zeros.zero_weight_count, 2)
        self.assertEqual(only_zeros.observation_count, 2)

        mixed = WeightedStats()
        mixed.update(10.0, 0.0)
        mixed.update(20.0, 3.0)
        mixed.update(30.0, 1.0)
        self.assertEqual(mixed.mean, 22.5)
        self.assertEqual(mixed.zero_weight_count, 1)
        self.assertEqual(mixed.observation_count, 3)

    def test_duplicate_update_ids_are_idempotent(self) -> None:
        stats = WeightedStats()
        records = make_records(500)
        for index, (value, weight) in enumerate(records):
            stats.update(value, weight, update_id=index)
        snapshot = (
            stats.total_weight,
            stats.mean,
            stats.variance,
            stats.observation_count,
        )
        for index, (value, weight) in enumerate(records):
            if index % 3 == 0:
                applied = stats.update(value * 9.0, weight * 9.0, update_id=index)
                self.assertFalse(applied)
        self.assertEqual(
            (stats.total_weight, stats.mean, stats.variance, stats.observation_count),
            snapshot,
        )

    def test_without_ids_every_update_counts(self) -> None:
        stats = WeightedStats()
        for _ in range(5):
            stats.update(4.0, 2.0)
        self.assertEqual(stats.total_weight, 10.0)
        self.assertEqual(stats.observation_count, 5)

    def test_extreme_weight_ratios(self) -> None:
        for huge, tiny in ((1e18, 1e-9), (1e15, 1e-6), (1e12, 1e-3)):
            stats = WeightedStats()
            stats.update(1e6, huge, "dominant")
            for index in range(2000):
                stats.update(1.0, tiny, f"tail{index}")
            tail_weight = 2000 * tiny
            expected_weight = huge + tail_weight
            expected_mean = (1e6 * huge + tail_weight) / expected_weight
            self.assertLess(
                relative_error(stats.total_weight, expected_weight), 1e-9
            )
            self.assertLess(relative_error(stats.mean, expected_mean), 1e-9)

    def test_invalid_inputs_rejected(self) -> None:
        with self.assertRaises(WeightedStatsError):
            WeightedStats().update(1.0, -0.1)
        with self.assertRaises(WeightedStatsError):
            WeightedStats().update(1.0, float("nan"))
        with self.assertRaises(WeightedStatsError):
            WeightedStats().update(float("inf"), 1.0)
        with self.assertRaises(WeightedStatsError):
            WeightedStats().update(1.0, float("inf"))


if __name__ == "__main__":
    unittest.main()
