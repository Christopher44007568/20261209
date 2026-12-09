import math
import unittest

from calibration_aggregator import (
    CalibrationAggregator,
    monotonicity_violations,
)


class BoundaryTests(unittest.TestCase):
    def test_rejects_invalid_boundaries(self):
        with self.assertRaises(ValueError):
            CalibrationAggregator([0.0, 0.0, 1.0])
        with self.assertRaises(ValueError):
            CalibrationAggregator([0.0, 0.8, 0.2, 1.0])
        with self.assertRaises(ValueError):
            CalibrationAggregator([0.5])

    def test_bucket_index_intervals(self):
        agg = CalibrationAggregator([0.0, 0.25, 0.5, 0.75, 1.0])
        self.assertEqual(agg.bucket_index(0.0), 0)
        self.assertEqual(agg.bucket_index(0.2499), 0)
        self.assertEqual(agg.bucket_index(0.25), 1)
        self.assertEqual(agg.bucket_index(1.0), 3)
        with self.assertRaises(ValueError):
            agg.bucket_index(-0.1)
        with self.assertRaises(ValueError):
            agg.bucket_index(1.01)

    def test_rebinning_preserves_all_samples(self):
        agg = CalibrationAggregator([0.0, 0.5, 1.0])
        rows = [(i, i / 10.0, i % 2) for i in range(11)]
        agg.add_samples(rows)
        self.assertEqual(len(agg), 11)
        agg.set_boundaries([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        self.assertEqual(len(agg), 11)
        stats = agg.bucket_stats()
        self.assertEqual(sum(row.count for row in stats), 11)
        self.assertEqual(sum(row.score_sum for row in stats), sum(r[1] for r in rows))
        self.assertEqual(sum(row.label_sum for row in stats), sum(r[2] for r in rows))
        self.assertEqual(agg.bucket_count, 5)

    def test_rebinning_can_create_and_fill_empty_buckets(self):
        agg = CalibrationAggregator([0.0, 1.0])
        agg.add_samples([("x", 0.1, 0), ("y", 0.95, 1)])
        agg.set_boundaries([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        stats = agg.bucket_stats()
        empty = [row.index for row in stats if row.is_empty]
        self.assertEqual(empty, [1, 2, 3])
        rates = agg.calibrated_rates()
        self.assertTrue(all(math.isfinite(rate) for rate in rates))
        self.assertEqual(monotonicity_violations(rates), 0)
        # Interior empty bucket interpolates between 0.0 and 1.0 anchors.
        self.assertAlmostEqual(rates[2], 0.5)


class DuplicateTests(unittest.TestCase):
    def test_upsert_replaces_instead_of_double_counting(self):
        agg = CalibrationAggregator([0.0, 0.5, 1.0])
        self.assertFalse(agg.add_sample("k", 0.1, 0))
        self.assertTrue(agg.add_sample("k", 0.1, 1))
        self.assertTrue(agg.add_sample("k", 0.7, 1))
        self.assertEqual(len(agg), 1)
        stats = agg.bucket_stats()
        self.assertEqual([row.count for row in stats], [0, 1])
        self.assertAlmostEqual(stats[1].label_sum, 1.0)
        self.assertAlmostEqual(stats[1].score_sum, 0.7)

    def test_batch_reports_replacement_count(self):
        agg = CalibrationAggregator([0.0, 0.5, 1.0])
        agg.add_samples([(1, 0.1, 0), (2, 0.9, 1)])
        replaced = agg.add_samples([(2, 0.8, 0), (3, 0.2, 1)])
        self.assertEqual(replaced, 1)
        self.assertEqual(len(agg), 3)

    def test_remove_and_membership(self):
        agg = CalibrationAggregator([0.0, 0.5, 1.0])
        agg.add_sample(42, 0.3, 1)
        self.assertIn(42, agg)
        self.assertTrue(agg.remove_sample(42))
        self.assertNotIn(42, agg)
        self.assertFalse(agg.remove_sample(42))
        self.assertEqual(sum(row.count for row in agg.bucket_stats()), 0)

    def test_non_string_and_falsy_ids(self):
        agg = CalibrationAggregator([0.0, 0.5, 1.0])
        for sample_id in (0, "", None, (1, 2)):
            self.assertFalse(agg.add_sample(sample_id, 0.1, 1))
            self.assertTrue(agg.add_sample(sample_id, 0.2, 0))
        self.assertEqual(len(agg), 4)
