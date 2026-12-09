from __future__ import annotations

import math
import random
import sys
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from stable_quantile import DEFAULT_PERCENTILES, SlidingWindowQuantile, relative_error


def reference_quantile(values: list[float], probability: float) -> float:
    ordered = sorted(values)
    if probability <= 0.0:
        return ordered[0]
    if probability >= 1.0:
        return ordered[-1]
    position = probability * (len(ordered) - 1)
    lower = math.floor(position)
    fraction = position - lower
    if lower >= len(ordered) - 1:
        return ordered[-1]
    low = ordered[lower]
    high = ordered[lower + 1]
    return low + (high - low) * fraction


def make_base_stream(count: int, seed: int = 20261209) -> list[float]:
    rng = random.Random(seed)
    values: list[float] = []
    for index in range(count):
        value = (
            120.0
            + 18.0 * math.sin(index / 31.0)
            + 7.0 * math.cos(index / 11.0)
            + rng.gauss(0.0, 2.5)
        )
        if index % 83 == 0:
            value += rng.choice((-35.0, 35.0))
        values.append(min(1000.0, max(1.0, value)))
    return values


class SlidingWindowCorrectnessTests(unittest.TestCase):
    def test_matches_exact_reference_after_evictions(self) -> None:
        window_size = 32
        stream = make_base_stream(500)
        summary = SlidingWindowQuantile(window_size)

        for index, value in enumerate(stream):
            summary.add(value)
            if index >= window_size - 1 and index % 17 == 0:
                start = index - window_size + 1
                current = stream[start : index + 1]
                for probability in DEFAULT_PERCENTILES:
                    actual = summary.quantile(probability)
                    expected = reference_quantile(current, probability)
                    self.assertLessEqual(
                        relative_error(actual, expected),
                        1e-12,
                        (index, probability, actual, expected),
                    )

        self.assertEqual(summary.size, window_size)
        self.assertEqual(summary.observed, len(stream))
        self.assertEqual(summary.values, tuple(sorted(stream[-window_size:])))

    def test_duplicates_and_known_eviction_order(self) -> None:
        summary = SlidingWindowQuantile(4)
        for value in (7.0, 7.0, 1.0, 3.0, 7.0, 2.0):
            summary.add(value)

        self.assertEqual(summary.values, (1.0, 2.0, 3.0, 7.0))
        self.assertEqual(summary.quantile(0.0), 1.0)
        self.assertEqual(summary.quantile(1.0), 7.0)
        self.assertAlmostEqual(summary.quantile(0.5), 2.5)

    def test_nearest_rank_interpolation(self) -> None:
        summary = SlidingWindowQuantile(4, interpolation="nearest")
        summary.extend([10.0, 20.0, 30.0, 40.0])
        self.assertEqual(summary.quantile(0.25), 10.0)
        self.assertEqual(summary.quantile(0.5), 20.0)
        self.assertEqual(summary.quantile(0.75), 30.0)
        self.assertEqual(summary.quantile(0.99), 40.0)

    def test_percentile_vector_is_nondecreasing(self) -> None:
        rng = random.Random(47)
        summary = SlidingWindowQuantile(512)
        summary.extend(rng.gauss(0.0, 1.0) for _ in range(512))
        values = summary.quantiles(DEFAULT_PERCENTILES)
        for previous, current in zip(values, values[1:]):
            self.assertLessEqual(previous, current)

    def test_invalid_probabilities_and_empty_query(self) -> None:
        summary = SlidingWindowQuantile(8)
        with self.assertRaises(Exception):
            summary.quantile(1.01)
        with self.assertRaises(Exception):
            summary.quantile(-0.01)
        with self.assertRaises(Exception):
            SlidingWindowQuantile(percentiles=(0.9, 0.1))
        with self.assertRaises(Exception):
            summary.quantile(0.5)
        with self.assertRaises(Exception):
            summary.add(float("nan"))
        with self.assertRaises(Exception):
            summary.add(float("inf"))

    def test_clear_retains_capacity(self) -> None:
        summary = SlidingWindowQuantile(16)
        summary.extend(range(100))
        before = summary.memory_bytes()
        summary.clear()
        self.assertEqual(summary.size, 0)
        self.assertEqual(summary.window_size, 16)
        self.assertEqual(len(summary._ring), 16)
        self.assertLess(summary.memory_bytes(), before)
        summary.add(42.0)
        self.assertEqual(summary.quantile(0.5), 42.0)


class TransformationAndBudgetTests(unittest.TestCase):
    TRANSFORMS = (
        (1.0, 0.0),
        (1000.0, 0.0),
        (1e6, 0.0),
        (1e12, -1_000_000_000.0),
        (1e-3, 1_000_000_000.0),
        (1.0, -10_000.0),
        (0.75, 250.0),
    )

    def test_amplification_translation_and_sliding_stability(self) -> None:
        base = make_base_stream(6000)
        window_size = 256
        checkpoints = {window_size - 1, 1023, 2047, 4095, len(base) - 1}

        for scale, shift in self.TRANSFORMS:
            summary = SlidingWindowQuantile(window_size)
            max_error = 0.0
            for index, base_value in enumerate(base):
                transformed = scale * base_value + shift
                summary.add(transformed)
                if index not in checkpoints:
                    continue
                start = index - window_size + 1
                current = [scale * item + shift for item in base[start : index + 1]]
                values = summary.quantiles(DEFAULT_PERCENTILES)
                self.assertEqual(len(values), len(DEFAULT_PERCENTILES))
                for probability, actual in zip(DEFAULT_PERCENTILES, values):
                    expected = reference_quantile(current, probability)
                    error = relative_error(actual, expected)
                    max_error = max(max_error, error)
                    self.assertLessEqual(error, 5e-2, (scale, shift, index, probability))
                for previous, current_value in zip(values, values[1:]):
                    self.assertLessEqual(previous, current_value)
            self.assertLess(max_error, 1e-9, (scale, shift, max_error))

    def test_transformed_quantiles_follow_affine_mapping(self) -> None:
        base = make_base_stream(3000)
        window_size = 128
        base_summary = SlidingWindowQuantile(window_size)
        transformed_summary = SlidingWindowQuantile(window_size)
        scale, shift = 1_000_000.0, 12_345_678.0

        for index, value in enumerate(base):
            base_summary.add(value)
            transformed_summary.add(scale * value + shift)
            if index == len(base) - 1:
                base_values = base_summary.quantiles(DEFAULT_PERCENTILES)
                transformed_values = transformed_summary.quantiles(DEFAULT_PERCENTILES)

        for probability, base_quantile, transformed_quantile in zip(
            DEFAULT_PERCENTILES, base_values, transformed_values
        ):
            expected = scale * base_quantile + shift
            self.assertLess(relative_error(transformed_quantile, expected), 1e-10)

    def test_memory_is_fixed_after_warmup(self) -> None:
        window_size = 512
        summary = SlidingWindowQuantile(window_size)
        rng = random.Random(99)
        for _ in range(window_size):
            summary.add(rng.random() * 1e6)
        warm_memory = summary.memory_bytes()

        for _ in range(20_000):
            summary.add(rng.random() * 1e9 + 1e12)

        self.assertEqual(summary.size, window_size)
        self.assertEqual(summary.observed, window_size + 20_000)
        self.assertLessEqual(summary.memory_bytes(), warm_memory + 128)
        self.assertLess(summary.memory_bytes(), 200_000)

    def test_update_latency_is_below_30_ms(self) -> None:
        window_size = 4096
        summary = SlidingWindowQuantile(window_size)
        rng = random.Random(123)
        for _ in range(window_size):
            summary.add(rng.gauss(0.0, 100.0) + 1e6)

        latencies_ms: list[float] = []
        for _ in range(3000):
            value = rng.gauss(0.0, 100.0) + 1e6
            started = time.perf_counter()
            summary.add(value)
            latencies_ms.append((time.perf_counter() - started) * 1000.0)

        latencies_ms.sort()
        p99 = latencies_ms[int(math.ceil(0.99 * len(latencies_ms))) - 1]
        self.assertLess(p99, 30.0, f"p99 update latency {p99:.3f} ms")


if __name__ == "__main__":
    unittest.main(verbosity=2)
