"""Latency benchmark for calibration bucket updates.

Runs standalone:

    python3 benchmarks/bench_aggregator.py

The slowest-5% (p95) bucket-update latency must stay below 20 ms for both
incremental sample upserts and boundary-change rebuilds.
"""

import gc
import random
import sys
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from calibration_aggregator import CalibrationAggregator

P95_LIMIT_SECONDS = 0.020
SAMPLE_COUNT = 100_000
TIMED_UPDATES = 400


def percentile(values, fraction):
    ordered = sorted(values)
    index = min(len(ordered) - 1, int(round(fraction * (len(ordered) - 1))))
    return ordered[index]


def summarize(name, latencies):
    p50 = percentile(latencies, 0.50) * 1_000
    p95 = percentile(latencies, 0.95) * 1_000
    p99 = percentile(latencies, 0.99) * 1_000
    maximum = max(latencies) * 1_000
    print(
        f"{name:28s} n={len(latencies):5d} "
        f"p50={p50:8.4f}ms p95={p95:8.4f}ms "
        f"p99={p99:8.4f}ms max={maximum:8.4f}ms"
    )
    return p95 / 1_000


class BucketUpdateLatencyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = random.Random(31)
        cls.aggregator = CalibrationAggregator(
            [i / 10 for i in range(11)]
        )
        cls.aggregator.add_samples(
            (i, rng.random(), rng.getrandbits(1))
            for i in range(SAMPLE_COUNT)
        )
        cls.rng = rng

    def setUp(self):
        gc.collect()
        gc.disable()
        self.addCleanup(gc.enable)

    def test_upsert_p95_under_20ms(self):
        latencies = []
        rng = self.rng
        for step in range(TIMED_UPDATES):
            sample_id = SAMPLE_COUNT + step
            score, label = rng.random(), rng.getrandbits(1)
            start = time.perf_counter()
            self.aggregator.add_sample(sample_id, score, label)
            latencies.append(time.perf_counter() - start)
        p95 = summarize("sample upsert", latencies)
        self.assertLess(p95, P95_LIMIT_SECONDS)

    def test_rebuild_p95_under_20ms(self):
        latencies = []
        rng = random.Random(77)
        for step in range(TIMED_UPDATES):
            split = rng.choice([5, 8, 12, 20, 32])
            edges = [i / split for i in range(split + 1)]
            start = time.perf_counter()
            self.aggregator.set_boundaries(edges)
            latencies.append(time.perf_counter() - start)
        p95 = summarize("boundary rebuild", latencies)
        self.assertLess(p95, P95_LIMIT_SECONDS)

    def test_snapshot_p95_under_20ms(self):
        latencies = []
        for _ in range(TIMED_UPDATES):
            start = time.perf_counter()
            self.aggregator.bucket_stats()
            latencies.append(time.perf_counter() - start)
        p95 = summarize("stats snapshot", latencies)
        self.assertLess(p95, P95_LIMIT_SECONDS)


if __name__ == "__main__":
    unittest.main(verbosity=2)
