import gc
import math
import time
import tracemalloc
import unittest

from standardized_metric import StandardizedMetric, standardize, standardize_last


class StandardizeBatchTests(unittest.TestCase):
    def test_regular_values_have_zero_mean_and_unit_variance(self) -> None:
        scores = standardize([1.0, 2.0, 3.0, 4.0])
        self.assertAlmostEqual(math.fsum(scores), 0.0)
        variance = math.fsum(score * score for score in scores) / len(scores)
        self.assertAlmostEqual(variance, 1.0)

    def test_zero_variance_returns_finite_zeros(self) -> None:
        for values in ([7.0, 7.0, 7.0], [1e300, 1e300], [0.0, 0.0], [3.0]):
            scores = standardize(values)
            self.assertEqual(scores, [0.0] * len(values))
            self.assertTrue(all(math.isfinite(score) for score in scores))

    def test_empty_and_single_value_inputs(self) -> None:
        self.assertEqual(standardize([]), [])
        self.assertEqual(standardize([42.0]), [0.0])
        with self.assertRaises(ValueError):
            standardize_last([])
        self.assertEqual(standardize_last([42.0]), 0.0)

    def test_tiny_and_huge_scales_stay_finite(self) -> None:
        for scale in (5e-324, 1e-300, 1e-200, 1e200, 1e300):
            scores = standardize([1.0 * scale, 2.0 * scale, 3.0 * scale])
            self.assertTrue(all(math.isfinite(score) for score in scores))
            self.assertLess(scores[0], scores[1])
            self.assertLess(scores[1], scores[2])

    def test_positive_global_scaling_preserves_scores_and_order(self) -> None:
        values = [0.1, 0.7, 1.4, 9.3, -2.0]
        baseline = standardize(values)
        baseline_order = sorted(range(len(values)), key=baseline.__getitem__)

        for scale in (1e-300, 1e-100, 1e100, 1e300):
            scaled = standardize([value * scale for value in values])
            scaled_order = sorted(range(len(values)), key=scaled.__getitem__)
            self.assertEqual(scaled_order, baseline_order)
            for expected, actual in zip(baseline, scaled):
                self.assertTrue(math.isclose(expected, actual, rel_tol=1e-14, abs_tol=1e-14))

    def test_subnormal_scale_is_not_treated_as_zero_variance(self) -> None:
        scores = standardize([5e-324, 1e-323, 1.5e-323])
        self.assertTrue(all(math.isfinite(score) for score in scores))
        self.assertLess(scores[0], 0.0)
        self.assertGreater(scores[-1], 0.0)

    def test_non_finite_values_are_rejected(self) -> None:
        for value in (math.nan, math.inf, -math.inf):
            with self.assertRaises(ValueError):
                standardize([0.0, value])


class StreamingMetricTests(unittest.TestCase):
    def test_window_is_fixed_and_scores_remain_finite(self) -> None:
        metric = StandardizedMetric(window_size=4)
        scores = [metric.update(value) for value in (1.0, 2.0, 3.0, 4.0, 5.0)]
        self.assertEqual(len(metric.values()), 4)
        self.assertTrue(all(math.isfinite(score) for score in scores))

    def test_constant_window_returns_zero(self) -> None:
        metric = StandardizedMetric(window_size=3)
        for _ in range(3):
            self.assertEqual(metric.update(8.0), 0.0)

    def test_window_becomes_constant_after_old_variance_leaves(self) -> None:
        metric = StandardizedMetric(window_size=3)
        metric.update(1.0)
        metric.update(7.0)
        self.assertNotEqual(metric.update(7.0), 0.0)
        metric.update(7.0)
        self.assertEqual(metric.update(7.0), 0.0)

    def test_tiny_window_values_stay_finite(self) -> None:
        metric = StandardizedMetric(window_size=8)
        for index in range(8):
            score = metric.update((index + 1) * 1e-300)
            self.assertTrue(math.isfinite(score))

    def test_global_scaling_preserves_streaming_scores(self) -> None:
        values = [0.25, -1.5, 3.0, 7.25, 2.0, 9.0]
        baseline_metric = StandardizedMetric(window_size=len(values))
        scaled_metric = StandardizedMetric(window_size=len(values))
        baseline = []
        scaled = []
        for value in values:
            baseline.append(baseline_metric.update(value))
            scaled.append(scaled_metric.update(value * 1e-250))
        for expected, actual in zip(baseline, scaled):
            self.assertTrue(math.isclose(expected, actual, rel_tol=1e-14, abs_tol=1e-14))

    def test_streaming_score_matches_current_window_batch(self) -> None:
        metric = StandardizedMetric(window_size=7)
        values = [
            0.25,
            -1.5,
            3.0,
            7.25,
            2.0,
            9.0,
            -4.0,
            1.0,
            1.0,
            0.0,
            8.0,
            -2.0,
        ]
        for value in values:
            score = metric.update(value)
            expected = standardize_last(metric.values())
            self.assertTrue(math.isclose(score, expected, rel_tol=1e-14, abs_tol=1e-14))

    def test_state_stays_bounded_by_window_not_history(self) -> None:
        metric = StandardizedMetric(window_size=17)
        tracemalloc.start()
        for index in range(200_000):
            metric.update(float(index % 23))
        gc.collect()
        current, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        self.assertEqual(len(metric.values()), 17)
        self.assertLess(current, 256 * 1024)
        self.assertLess(peak, 1024 * 1024)

    def test_update_completes_under_five_milliseconds(self) -> None:
        metric = StandardizedMetric(window_size=100_000)
        for index in range(100_000):
            metric.update(math.sin(index))
        elapsed = []
        for index in range(1_000):
            update_start = time.perf_counter()
            metric.update(math.sin(index + 2048))
            elapsed.append((time.perf_counter() - update_start) * 1000.0)
        self.assertLess(max(elapsed), 5.0)

    def test_invalid_construction_and_values(self) -> None:
        for window_size in (0, -1):
            with self.assertRaises(ValueError):
                StandardizedMetric(window_size)
        with self.assertRaises(TypeError):
            StandardizedMetric(2.5)
        metric = StandardizedMetric(2)
        with self.assertRaises(ValueError):
            metric.update(math.nan)

    def test_clear_resets_state(self) -> None:
        metric = StandardizedMetric(window_size=4)
        metric.update(1.0)
        metric.update(2.0)
        metric.clear()
        self.assertEqual(len(metric), 0)
        self.assertEqual(metric.values(), [])


if __name__ == "__main__":
    unittest.main()
