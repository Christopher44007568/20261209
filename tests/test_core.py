import math
import random
import unittest

from drift_detector import DriftDetector, detect_drift


def normal_stream(seed, count, mean=0.0, std=1.0):
    rng = random.Random(seed)
    return [rng.gauss(mean, std) for _ in range(count)]


class DetectorContractTests(unittest.TestCase):
    def test_records_only_scalar_state(self):
        detector = DriftDetector()
        scalar_types = (int, float, bool, type(None))
        for name in DriftDetector.__slots__:
            self.assertIsInstance(getattr(detector, name), scalar_types, name)

        stream = normal_stream(1, 5000)
        for value in stream:
            detector.update(value)

        for name in DriftDetector.__slots__:
            self.assertIsInstance(getattr(detector, name), scalar_types, name)

    def test_rejects_non_finite_samples(self):
        detector = DriftDetector(warmup=16)
        for value in (float("nan"), float("inf"), float("-inf")):
            with self.assertRaises(ValueError):
                detector.update(value)

    def test_requires_reasonable_configuration(self):
        with self.assertRaises(ValueError):
            DriftDetector(warmup=8)
        with self.assertRaises(ValueError):
            DriftDetector(relearn=-1)
        with self.assertRaises(ValueError):
            DriftDetector(drift=-0.1)
        with self.assertRaises(ValueError):
            DriftDetector(threshold=0)
        with self.assertRaises(ValueError):
            detect_drift([], chunk_size=0)

    def test_no_alarm_before_warmup(self):
        detector = DriftDetector(warmup=64, relearn=8)
        for _ in range(64):
            self.assertFalse(detector.update(1e12))
        self.assertTrue(detector.ready)


class ReproducibilityTests(unittest.TestCase):
    def test_chunking_does_not_change_alarm_indices(self):
        stream = (
            normal_stream(2, 700, mean=0.0)
            + normal_stream(3, 600, mean=2.0)
            + normal_stream(4, 600, mean=-1.0)
        )
        baseline = detect_drift(stream, chunk_size=1)
        for chunk_size in (2, 17, 64, 511, 2048):
            self.assertEqual(
                detect_drift(stream, chunk_size=chunk_size),
                baseline,
                f"chunk size {chunk_size}",
            )

    def test_repeated_runs_are_identical(self):
        stream = normal_stream(5, 1500, mean=0.5)
        first = detect_drift(stream, chunk_size=13)
        second = detect_drift(stream, chunk_size=13)
        self.assertEqual(first, second)

    def test_direct_updates_match_feed(self):
        stream = (
            normal_stream(6, 900)
            + normal_stream(7, 500, mean=1.5)
        )
        direct = DriftDetector()
        direct_alarms = []
        for index, value in enumerate(stream):
            if direct.update(value):
                direct_alarms.append(index)

        chunked = DriftDetector()
        chunk_alarms = []
        for start in range(0, len(stream), 37):
            chunk_alarms.extend(chunked.feed(stream[start : start + 37]))

        self.assertEqual(direct_alarms, chunk_alarms)


class StatisticalBehaviourTests(unittest.TestCase):
    def test_stationary_false_positive_rate_below_one_percent(self):
        trials = 200
        false_alarms = 0
        for seed in range(10000, 10000 + trials):
            detector = DriftDetector()
            rng = random.Random(seed)
            for _ in range(20000):
                if detector.update(rng.gauss(0.0, 1.0)):
                    false_alarms += 1
                    break
        self.assertLess(false_alarms / trials, 0.01)

    def test_one_sigma_shift_detected_within_100_samples(self):
        delays = []
        for seed in range(9500, 9530):
            detector = DriftDetector()
            rng = random.Random(seed)
            for _ in range(600):
                detector.update(rng.gauss(0.0, 1.0))
            for delay in range(120):
                if detector.update(rng.gauss(1.0, 1.0)):
                    delays.append(delay)
                    break
        self.assertEqual(len(delays), 30)
        self.assertLessEqual(max(delays), 100)

    def test_detects_negative_and_repeated_drifts(self):
        detector = DriftDetector()
        rng = random.Random(991)
        for _ in range(600):
            detector.update(rng.gauss(0.0, 1.0))

        first = None
        for index in range(600):
            if detector.update(rng.gauss(2.0, 1.0)):
                first = index
                break
        self.assertIsNotNone(first)
        for _ in range(first + 1, 600):
            detector.update(rng.gauss(2.0, 1.0))

        second = None
        for index in range(600):
            if detector.update(rng.gauss(-1.0, 1.0)):
                second = index
                break
        self.assertIsNotNone(second)

    def test_constant_baseline_can_be_monitored(self):
        detector = DriftDetector(warmup=32, relearn=8)
        for _ in range(32):
            self.assertFalse(detector.update(4.0))
        for _ in range(10):
            self.assertFalse(detector.update(4.0))
        self.assertTrue(math.isfinite(detector.baseline_std))
        self.assertTrue(detector.update(100.0))

    def test_single_sample_relearn_rearms_detector(self):
        detector = DriftDetector(warmup=64, relearn=1)
        for _ in range(64):
            detector.update(0.0)
        self.assertTrue(detector.update(10.0))
        self.assertEqual(detector.alarm_count, 1)
        self.assertFalse(detector.update(10.0))
        self.assertFalse(detector.update(10.0))


if __name__ == "__main__":
    unittest.main()
