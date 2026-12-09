import math
import random
import unittest

from calibration_aggregator import CalibrationAggregator, ece


class EmptyBucketTests(unittest.TestCase):
    def test_no_samples_returns_nan_rates(self):
        agg = CalibrationAggregator([0.0, 0.5, 1.0])
        rates = agg.calibrated_rates()
        self.assertEqual(len(rates), 2)
        self.assertTrue(all(math.isnan(rate) for rate in rates))
        self.assertTrue(math.isnan(agg.expected_calibration_error()))

    def test_leading_and_trailing_empty_buckets(self):
        agg = CalibrationAggregator([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        agg.add_samples([("a", 0.45, 0), ("b", 0.55, 1)])
        rates = agg.calibrated_rates()
        # Leading buckets fill with the first anchor, trailing with last.
        self.assertEqual(rates[0], rates[2])
        self.assertEqual(rates[4], rates[3])
        self.assertEqual(agg.monotonicity_violations(), 0)


class MonotonicityTests(unittest.TestCase):
    def test_pava_forces_monotone_output(self):
        agg = CalibrationAggregator([0.0, 0.25, 0.5, 0.75, 1.0])
        # Deliberately decreasing empirical positive rates per bucket.
        rows = []
        sample_id = 0
        for bucket, positive in ((0, 9), (1, 6), (2, 3), (3, 1)):
            for _ in range(10):
                score = 0.05 + bucket * 0.25 + 0.01 * (sample_id % 5)
                label = 1 if sample_id % 10 < positive else 0
                rows.append((sample_id, score, label))
                sample_id += 1
        agg.add_samples(rows)
        rates = agg.calibrated_rates()
        self.assertEqual(agg.monotonicity_violations(), 0)
        for left, right in zip(rates, rates[1:]):
            self.assertLessEqual(left, right + 1e-12)

    def test_monotone_after_every_boundary_change(self):
        rng = random.Random(7)
        agg = CalibrationAggregator([0.0, 0.5, 1.0])
        agg.add_samples(
            (i, rng.random(), rng.getrandbits(1)) for i in range(500)
        )
        for split in (3, 5, 8, 13, 21):
            edges = [index / split for index in range(split + 1)]
            agg.set_boundaries(edges)
            self.assertEqual(agg.monotonicity_violations(), 0)


class CalibrationErrorTests(unittest.TestCase):
    def test_perfectly_calibrated_data_under_one_percent(self):
        rng = random.Random(2026)
        bucket_count = 10
        agg = CalibrationAggregator(
            [index / bucket_count for index in range(bucket_count + 1)]
        )
        samples_per_bucket = 20_000
        sample_id = 0
        for bucket in range(bucket_count):
            target = (bucket + 0.5) / bucket_count
            for _ in range(samples_per_bucket):
                score = target + (rng.random() - 0.5) * 0.05
                score = min(max(score, bucket / bucket_count + 1e-9),
                            (bucket + 1) / bucket_count - 1e-9)
                label = 1 if rng.random() < target else 0
                agg.add_sample(sample_id, score, label)
                sample_id += 1
        error = agg.expected_calibration_error()
        self.assertLess(error, 0.01)

    def test_ece_excludes_empty_buckets(self):
        agg = CalibrationAggregator([0.0, 0.25, 0.5, 0.75, 1.0])
        agg.add_samples([("a", 0.1, 0), ("b", 0.2, 0),
                         ("c", 0.9, 1), ("d", 0.95, 1)])
        stats = [row for row in agg.bucket_stats() if row.count > 0]
        manual = ece(stats)
        self.assertAlmostEqual(agg.expected_calibration_error(), manual)
        self.assertTrue(math.isfinite(manual))
