"""Correctness and robustness tests for the online covariance library."""

import math
import random
import unittest

from online_cov import CovarianceAccumulator, merge
from online_cov.accumulator import LISTWISE, PAIRWISE


def reference_stats(rows, k, policy, ddof=1):
    """Plain, obviously-correct batch reference implementation."""
    kept = []
    for row in rows:
        observed = [v is not None and not (isinstance(v, float) and math.isnan(v))
                    for v in row]
        if policy == LISTWISE and not all(observed):
            continue
        kept.append(row)

    def vals(i, joint_with=None):
        out = []
        for row in kept:
            ok = row[i] is not None and not (
                isinstance(row[i], float) and math.isnan(row[i])
            )
            if joint_with is not None:
                j = joint_with
                ok = ok and row[j] is not None and not (
                    isinstance(row[j], float) and math.isnan(row[j])
                )
            if ok:
                out.append(float(row[i]))
        return out

    means = [sum(vals(i)) / len(vals(i)) if vals(i) else math.nan
             for i in range(k)]

    def variance(i):
        data = vals(i)
        if len(data) <= ddof:
            return math.nan
        m = sum(data) / len(data)
        return sum((x - m) ** 2 for x in data) / (len(data) - ddof)

    def covariance(i, j):
        if i == j:
            return variance(i)
        xs, ys = vals(i, j), vals(j, i)
        if len(xs) <= ddof:
            return math.nan
        mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
        return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / (
            len(xs) - ddof
        )

    cov = [[covariance(i, j) for j in range(k)] for i in range(k)]
    return means, cov


def balanced_merge(chunks):
    if len(chunks) == 1:
        return chunks[0]
    mid = len(chunks) // 2
    return balanced_merge(chunks[:mid]).merge(balanced_merge(chunks[mid:]))


def make_dataset(n, k, missing_frac, offset, scale, seed):
    rng = random.Random(seed)
    rows = []
    for _ in range(n):
        row = []
        shared = rng.gauss(0.0, 1.0)
        for j in range(k):
            value = offset + scale * (shared + 0.5 * rng.gauss(0.0, 1.0))
            if rng.random() < missing_frac:
                row.append(None if rng.random() < 0.5 else math.nan)
            else:
                row.append(value)
        rows.append(row)
    return rows


class CorrectnessTests(unittest.TestCase):
    def test_matches_batch_reference_pairwise(self):
        rows = make_dataset(n=800, k=4, missing_frac=0.3, offset=50.0,
                            scale=3.0, seed=11)
        acc = CovarianceAccumulator(4, PAIRWISE).update_many(rows)
        ref_means, ref_cov = reference_stats(rows, 4, PAIRWISE)
        for i in range(4):
            self.assertAlmostEqual(acc.mean(i), ref_means[i], places=12)
            for j in range(4):
                self.assertAlmostEqual(acc.covariance(i, j),
                                       ref_cov[i][j], places=10)
        self.assertEqual(acc.rows, 800)
        self.assertEqual(acc.missing_count(0)
                         + acc.count(0), 800)

    def test_matches_batch_reference_listwise(self):
        rows = make_dataset(n=500, k=3, missing_frac=0.3, offset=-20.0,
                            scale=2.0, seed=12)
        acc = CovarianceAccumulator(3, LISTWISE).update_many(rows)
        ref_means, ref_cov = reference_stats(rows, 3, LISTWISE)
        for i in range(3):
            self.assertAlmostEqual(acc.mean(i), ref_means[i], places=12)
            for j in range(3):
                self.assertAlmostEqual(acc.covariance(i, j),
                                       ref_cov[i][j], places=10)

    def test_correlation_bounds_and_constant_column(self):
        rows = [[1.0 + i, 2.0 * i, 7.0] for i in range(50)]
        acc = CovarianceAccumulator(3).update_many(rows)
        self.assertAlmostEqual(acc.correlation(0, 1), 1.0, places=12)
        self.assertTrue(math.isnan(acc.correlation(0, 2)))
        self.assertEqual(acc.variance(2), 0.0)

    def test_empty_and_insufficient(self):
        acc = CovarianceAccumulator(2)
        self.assertTrue(math.isnan(acc.mean(0)))
        self.assertTrue(math.isnan(acc.covariance(0, 1)))
        acc.update([1.0, None])
        self.assertTrue(math.isnan(acc.covariance(0, 1)))
        self.assertEqual(acc.pair_count(0, 1), 0)

    def test_rejects_non_finite(self):
        acc = CovarianceAccumulator(1)
        with self.assertRaises(ValueError):
            acc.update([math.inf])


class MergeOrderTests(unittest.TestCase):
    def test_merge_equals_single_stream(self):
        rows = make_dataset(600, 3, 0.2, 100.0, 4.0, seed=21)
        whole = CovarianceAccumulator(3).update_many(rows)
        chunks = [CovarianceAccumulator(3).update_many(batch)
                  for batch in (rows[:150], rows[150:400], rows[400:])]
        folded = merge(*chunks)
        for i in range(3):
            self.assertAlmostEqual(folded.mean(i), whole.mean(i), places=12)
            for j in range(3):
                self.assertAlmostEqual(folded.covariance(i, j),
                                       whole.covariance(i, j), places=10)

    def test_order_independence_under_1e8(self):
        rows = make_dataset(960, 4, 0.3, 1000.0, 5.0, seed=22)
        max_dev = 0.0
        for seed in range(5):
            rng = random.Random(100 + seed)
            indices = list(range(len(rows)))
            rng.shuffle(indices)
            blocks, start = [], 0
            sizes = [8, 16, 24, 32, 40, 48, 64, 72]
            while start < len(indices):
                size = rng.choice(sizes)
                block = [rows[idx] for idx in indices[start:start + size]]
                blocks.append(CovarianceAccumulator(4).update_many(block))
                start += size
            left = blocks[0]
            for block in blocks[1:]:
                left = left.merge(block)
            tree = balanced_merge(blocks)
            reversed_left = blocks[-1]
            for block in blocks[-2::-1]:
                reversed_left = reversed_left.merge(block)
            for i in range(4):
                for j in range(4):
                    a = left.covariance(i, j)
                    for b in (tree.covariance(i, j),
                              reversed_left.covariance(i, j)):
                        if not math.isnan(a):
                            max_dev = max(max_dev, abs(a - b))
        self.assertLess(max_dev, 1e-8)


class HugeOffsetTests(unittest.TestCase):
    def test_huge_offset_lazy_origin(self):
        rng = random.Random(31)
        rows = [[1e12 + rng.gauss(0.0, 1.0),
                 1e12 + rng.gauss(0.0, 1.0)] for _ in range(400)]
        acc = CovarianceAccumulator(2).update_many(rows)
        _, ref_cov = reference_stats(rows, 2, PAIRWISE)
        self.assertAlmostEqual(acc.variance(0), ref_cov[0][0], delta=1e-6)
        self.assertLess(abs(acc.variance(0) - ref_cov[0][0]),
                        1e-3 * max(1.0, abs(ref_cov[0][0])))

    def test_huge_offset_explicit_offset(self):
        rng = random.Random(32)
        rows = [[-1e9 + 0.1 * i + rng.gauss(0.0, 0.01),
                 1e9 - 0.05 * i + rng.gauss(0.0, 0.01)]
                for i in range(300)]
        acc = CovarianceAccumulator(2, offsets=[-1e9, 1e9]).update_many(rows)
        _, ref_cov = reference_stats(rows, 2, PAIRWISE)
        self.assertAlmostEqual(acc.covariance(0, 1),
                               ref_cov[0][1], delta=1e-10)

    def test_merge_with_different_origins(self):
        rng = random.Random(33)
        rows_a = [[1e6 + rng.gauss(0.0, 1.0),
                   1e6 + rng.gauss(0.0, 1.0)] for _ in range(120)]
        rows_b = [[-1e6 + rng.gauss(0.0, 1.0),
                   -1e6 + rng.gauss(0.0, 1.0)] for _ in range(120)]
        merged = (CovarianceAccumulator(2).update_many(rows_a)
                  .merge(CovarianceAccumulator(2).update_many(rows_b)))
        _, ref_cov = reference_stats(rows_a + rows_b, 2, PAIRWISE)
        self.assertAlmostEqual(merged.variance(0),
                               ref_cov[0][0], delta=1e-3)


class MissingStabilityTests(unittest.TestCase):
    def test_thirty_percent_missing_stable(self):
        rows = make_dataset(1000, 5, 0.3, 30.0, 2.0, seed=41)
        acc = CovarianceAccumulator(5, PAIRWISE).update_many(rows)
        ref_means, ref_cov = reference_stats(rows, 5, PAIRWISE)
        for i in range(5):
            self.assertGreater(acc.count(i), 600)
            self.assertAlmostEqual(acc.mean(i), ref_means[i], places=11)
            for j in range(5):
                self.assertAlmostEqual(acc.covariance(i, j),
                                       ref_cov[i][j], places=9)
            self.assertTrue(-1.0 <= acc.correlation(i, (i + 1) % 5) <= 1.0)

    def test_all_missing_column(self):
        acc = CovarianceAccumulator(2)
        acc.update_many([[1.0, None], [2.0, math.nan]])
        self.assertEqual(acc.count(1), 0)
        self.assertTrue(math.isnan(acc.mean(1)))
        self.assertEqual(acc.variance(0), 0.5)


class HeavyMissingTests(unittest.TestCase):
    def test_fifty_percent_missing_against_reference(self):
        rows = make_dataset(800, 4, 0.5, 250.0, 1.2, seed=61)
        acc = CovarianceAccumulator(4, PAIRWISE).update_many(rows)
        _, ref_cov = reference_stats(rows, 4, PAIRWISE)
        for i in range(4):
            self.assertGreater(acc.count(i), 350)
            for j in range(4):
                self.assertAlmostEqual(acc.covariance(i, j),
                                       ref_cov[i][j], places=9)

    def test_repeated_merge_matches_stream(self):
        rows = make_dataset(500, 3, 0.35, 700.0, 2.5, seed=62)
        whole = CovarianceAccumulator(3).update_many(rows)
        rng = random.Random(63)
        acc = CovarianceAccumulator(3)
        # Merge single-row accumulators in shuffled order.
        shuffled_rows = list(rows)
        rng.shuffle(shuffled_rows)
        for row in shuffled_rows:
            acc = acc.merge(CovarianceAccumulator(3).update(row))
        for i in range(3):
            for j in range(3):
                self.assertAlmostEqual(acc.covariance(i, j),
                                       whole.covariance(i, j), places=9)


class SerializationTests(unittest.TestCase):
    def test_round_trip_preserves_state(self):
        rows = make_dataset(200, 3, 0.25, 40.0, 1.5, seed=51)
        acc = CovarianceAccumulator(3).update_many(rows)
        restored = CovarianceAccumulator.from_dict(acc.to_dict())
        extra = CovarianceAccumulator(3).update_many(rows[:50])
        merged_a = acc.merge(extra)
        merged_b = restored.merge(extra)
        for i in range(3):
            for j in range(3):
                self.assertEqual(merged_a.covariance(i, j),
                                 merged_b.covariance(i, j))


if __name__ == "__main__":
    unittest.main(verbosity=2)

