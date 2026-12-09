import random
import unittest

from calibration_aggregator import CalibrationAggregator


def reference_stats(boundaries, samples):
    """Brute-force bucket aggregates from the deduplicated sample map."""
    bucket_count = len(boundaries) - 1
    counts = [0] * bucket_count
    score_sums = [0.0] * bucket_count
    label_sums = [0.0] * bucket_count
    for score, label in samples.values():
        index = bucket_count - 1 if score == boundaries[-1] else (
            max(i for i in range(bucket_count)
                if boundaries[i] <= score < boundaries[i + 1])
        )
        counts[index] += 1
        score_sums[index] += score
        label_sums[index] += label
    return counts, score_sums, label_sums


class IncrementalConsistencyTests(unittest.TestCase):
    def test_matches_reference_under_mutations_and_rebins(self):
        rng = random.Random(99)
        agg = CalibrationAggregator([0.0, 0.5, 1.0])
        samples = {}
        for _ in range(3_000):
            action = rng.random()
            sample_id = rng.randrange(400)
            if action < 0.7 or sample_id not in samples:
                score = rng.random()
                label = rng.getrandbits(1)
                agg.add_sample(sample_id, score, label)
                samples[sample_id] = (score, label)
            else:
                agg.remove_sample(sample_id)
                samples.pop(sample_id, None)

            if rng.random() < 0.1:
                split = rng.choice([2, 4, 7, 10])
                edges = [i / split for i in range(split + 1)]
                agg.set_boundaries(edges)

            edges = list(agg.boundaries)
            counts, score_sums, label_sums = reference_stats(edges, samples)
            stats = agg.bucket_stats()
            self.assertEqual(len(agg), len(samples))
            self.assertEqual([row.count for row in stats], counts)
            for row, score_sum, label_sum in zip(stats, score_sums, label_sums):
                self.assertAlmostEqual(row.score_sum, score_sum)
                self.assertAlmostEqual(row.label_sum, label_sum)
            self.assertEqual(agg.monotonicity_violations(), 0)

    def test_rebuild_from_deduped_rows_matches(self):
        rng = random.Random(17)
        agg = CalibrationAggregator([0.0, 0.25, 0.5, 0.75, 1.0])
        latest = {}
        for _ in range(1_000):
            sample_id = rng.randrange(100)
            score, label = rng.random(), rng.getrandbits(1)
            agg.add_sample(sample_id, score, label)
            latest[sample_id] = (score, label)
        rebuilt = CalibrationAggregator([0.0, 0.25, 0.5, 0.75, 1.0])
        rebuilt.add_samples(
            (sample_id, score, label)
            for sample_id, (score, label) in latest.items()
        )
        self.assertEqual(
            [row.count for row in agg.bucket_stats()],
            [row.count for row in rebuilt.bucket_stats()],
        )
        self.assertEqual(agg.calibrated_rates(), rebuilt.calibrated_rates())


if __name__ == "__main__":
    unittest.main()
