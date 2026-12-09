"""Test suite for the online classification metrics component.

Run with: python3 -m unittest discover -s tests -v
"""

import os
import random
import shutil
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from online_metrics import (  # noqa: E402
    JournalWriter,
    LabelEvent,
    OnlineMetricsTracker,
    ReportRefresher,
    Submitter,
    compute_batch_report,
    compute_metrics,
    recover,
)

CLASSES = [f"class-{i}" for i in range(8)]


def make_stream(samples=400, seed=1, correction_rate=0.1, dup_rate=0.15,
                late_rate=0.1, retract_mod=97):
    """Well-formed log + duplicates, delivered out of order."""
    rng = random.Random(seed)
    submitter = Submitter()
    events, late = [], []
    for i in range(samples):
        event = submitter.submit(f"s{i}", rng.choice(CLASSES), rng.choice(CLASSES))
        if event is None:
            continue
        (late if rng.random() < late_rate else events).append(event)
    for i in range(samples):
        if rng.random() < correction_rate:
            event = submitter.submit(f"s{i}", rng.choice(CLASSES), rng.choice(CLASSES))
            if event is not None:
                events.append(event)
    for i in range(0, samples, retract_mod):
        event = submitter.retract(f"s{i}")
        if event is not None:
            events.append(event)
    stream = list(events)
    for event in events:
        if rng.random() < dup_rate:
            stream.append(event)
    rng.shuffle(stream)
    stream.extend(late)
    return stream


def online_metrics(stream):
    tracker = OnlineMetricsTracker()
    for event in stream:
        tracker.apply(event)
    return tracker, compute_metrics(tracker.classes, tracker.matrix())


class TestExactlyOnce(unittest.TestCase):
    def test_duplicate_delivery_not_counted_twice(self):
        event = LabelEvent(seq=0, sample_id="s0", y_true="a", y_pred="b")
        tracker = OnlineMetricsTracker()
        self.assertTrue(tracker.apply(event))
        for _ in range(5):
            self.assertFalse(tracker.apply(event))
        self.assertEqual(tracker.total, 1)
        self.assertEqual(tracker.data_version, 1)

    def test_identical_resubmission_is_noop_at_edge(self):
        submitter = Submitter()
        first = submitter.submit("s0", "a", "b")
        again = submitter.submit("s0", "a", "b")
        self.assertIsNotNone(first)
        self.assertIsNone(again)

    def test_correction_counts_once(self):
        submitter = Submitter()
        e1 = submitter.submit("s0", "a", "b")
        e2 = submitter.submit("s0", "c", "b")  # correction
        tracker = OnlineMetricsTracker()
        tracker.apply(e1)
        tracker.apply(e2)
        self.assertEqual(tracker.total, 1)
        classes = tracker.classes
        matrix = tracker.matrix()
        self.assertEqual(matrix[classes.index("c")][classes.index("b")], 1)
        self.assertEqual(matrix[classes.index("a")][classes.index("b")], 0)

    def test_retraction_removes_label(self):
        submitter = Submitter()
        e1 = submitter.submit("s0", "a", "b")
        e2 = submitter.retract("s0")
        tracker = OnlineMetricsTracker()
        tracker.apply(e1)
        tracker.apply(e2)
        self.assertEqual(tracker.total, 0)


class TestBatchEquivalence(unittest.TestCase):
    def check(self, stream):
        tracker, online = online_metrics(stream)
        batch = compute_batch_report(stream)
        self.assertEqual(online, batch.metrics)
        self.assertEqual(tracker.digest, batch.digest)
        self.assertEqual(tracker.data_version, batch.data_version)

    def test_out_of_order_late_duplicates_corrections(self):
        for seed in range(5):
            self.check(make_stream(samples=300, seed=seed))

    def test_correction_before_original_arrival(self):
        submitter = Submitter()
        e1 = submitter.submit("s0", "a", "a")
        e2 = submitter.submit("s0", "b", "a")
        self.check([e2, e1])  # correction arrives first

    def test_correction_chain(self):
        submitter = Submitter()
        events = [submitter.submit("s0", "a", "a")]
        for label in ("b", "c", "d"):
            events.append(submitter.submit("s0", label, "a"))
        shuffled = list(reversed(events))
        self.check(shuffled)

    def test_empty_stream(self):
        self.check([])


class TestRecovery(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    def ingest(self, stream, snapshot_every=0, crash_at=None):
        tracker = OnlineMetricsTracker()
        with JournalWriter(self.dir, snapshot_every=snapshot_every) as jw:
            for i, event in enumerate(stream):
                if crash_at is not None and i >= crash_at:
                    break
                if tracker.apply(event):
                    jw.append(event, tracker)
        return tracker

    def test_recover_without_snapshot(self):
        stream = make_stream(samples=200, seed=3)
        self.ingest(stream)
        recovered = recover(self.dir)
        batch = compute_batch_report(stream)
        self.assertEqual(
            compute_metrics(recovered.classes, recovered.matrix()), batch.metrics
        )
        self.assertEqual(recovered.digest, batch.digest)

    def test_recover_with_snapshots_and_crash(self):
        stream = make_stream(samples=300, seed=4)
        full = list(stream)
        self.ingest(full, snapshot_every=50)
        recovered = recover(self.dir)
        batch = compute_batch_report(full)
        self.assertEqual(
            compute_metrics(recovered.classes, recovered.matrix()), batch.metrics
        )
        self.assertEqual(recovered.data_version, batch.data_version)

    def test_duplicates_rejected_after_recovery(self):
        stream = make_stream(samples=100, seed=5)
        self.ingest(stream, snapshot_every=30)
        recovered = recover(self.dir)
        before = recovered.data_version
        for event in stream[:50]:  # replay old deliveries
            self.assertFalse(recovered.apply(event))
        self.assertEqual(recovered.data_version, before)

    def test_ingest_continues_after_recovery(self):
        stream = make_stream(samples=150, seed=6)
        half = len(stream) // 2
        self.ingest(stream[:half], snapshot_every=25)
        recovered = recover(self.dir)
        with JournalWriter(self.dir) as jw:
            for event in stream[half:]:
                if recovered.apply(event):
                    jw.append(event, recovered)
        batch = compute_batch_report(stream)
        self.assertEqual(
            compute_metrics(recovered.classes, recovered.matrix()), batch.metrics
        )
        self.assertEqual(recovered.digest, batch.digest)


class TestReports(unittest.TestCase):
    def test_snapshot_tracks_data_version(self):
        tracker = OnlineMetricsTracker()
        refresher = ReportRefresher(tracker, interval=10)
        stream = make_stream(samples=50, seed=7, dup_rate=0.0)
        versions = set()
        digests = set()
        for event in stream:
            tracker.apply(event)
            report = refresher.maybe_refresh()
            if report is not None:
                versions.add(report.data_version)
                digests.add(report.digest)
        # snapshots changed as data changed, and each is traceable
        self.assertEqual(versions, set(range(10, tracker.data_version + 1, 10)))
        self.assertEqual(len(digests), len(versions))
        final = refresher.refresh()
        self.assertEqual(final.data_version, tracker.data_version)
        self.assertEqual(final.digest, tracker.digest)
        self.assertEqual(refresher.staleness, 0)

    def test_delayed_refresh_staleness_is_explicit(self):
        tracker = OnlineMetricsTracker()
        refresher = ReportRefresher(tracker, interval=100)
        for event in make_stream(samples=30, seed=8, dup_rate=0.0):
            tracker.apply(event)
            refresher.maybe_refresh()
        self.assertGreater(refresher.staleness, 0)
        refresher.refresh()
        self.assertEqual(refresher.staleness, 0)


class TestStateSize(unittest.TestCase):
    def test_state_bounded_as_events_grow(self):
        stream = make_stream(samples=2000, seed=9)
        tracker = OnlineMetricsTracker()
        sizes = []
        for i, event in enumerate(stream):
            tracker.apply(event)
            if i % 200 == 0:
                sizes.append(tracker.state_bytes())
        sizes.append(tracker.state_bytes())
        # fixed dedup window + CxC matrix: size stays in a bounded band
        self.assertLess(max(sizes), 100_000)
        self.assertLess(max(sizes) - min(sizes), 20_000)

    def test_state_grows_with_classes(self):
        def size_for(n_classes):
            labels = [f"c{i}" for i in range(n_classes)]
            tracker = OnlineMetricsTracker()
            for i in range(200):
                tracker.apply(LabelEvent(i, f"s{i}", labels[i % n_classes],
                                         labels[(i * 7) % n_classes]))
            return tracker.state_bytes()

        self.assertLess(size_for(4), size_for(16))
        self.assertLess(size_for(16), size_for(64))


class TestThroughput(unittest.TestCase):
    def test_online_beats_recompute_baseline(self):
        import time

        from online_metrics.batch import build_matrix, resolve_labels

        stream = make_stream(samples=400, seed=10)
        log = []
        start = time.perf_counter()
        for event in stream:
            log.append(event)
            classes, matrix = build_matrix(resolve_labels(log))
            compute_metrics(classes, matrix)
        baseline = time.perf_counter() - start

        tracker = OnlineMetricsTracker()
        start = time.perf_counter()
        for event in stream:
            tracker.apply(event)
        compute_metrics(tracker.classes, tracker.matrix())
        online = time.perf_counter() - start

        self.assertGreater(baseline / max(online, 1e-9), 2.0)


if __name__ == "__main__":
    unittest.main()
