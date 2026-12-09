from __future__ import annotations

import math
import random
import sys
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from stable_clusters import StableClusterer, partition_signature
from stable_clusters.errors import DuplicateSampleError, InvalidVectorError


def make_blob_stream(
    seed: int = 17,
    cluster_count: int = 5,
    samples_per_cluster: int = 24,
    dimension: int = 8,
    scale: float = 0.16,
    spacing: float = 4.0,
) -> list[tuple[str, tuple[float, ...]]]:
    rng = random.Random(seed)
    stream: list[tuple[str, tuple[float, ...]]] = []
    for cluster_index in range(cluster_count):
        center = [0.0] * dimension
        center[0] = (cluster_index % 3) * spacing
        center[1] = (cluster_index // 3) * spacing
        for sample_index in range(samples_per_cluster):
            vector = tuple(center[axis] + rng.gauss(0.0, scale) for axis in range(dimension))
            stream.append((f"c{cluster_index}-s{sample_index}", vector))
    return stream


def assert_invariants(testcase: unittest.TestCase, clusterer: StableClusterer) -> None:
    labels = clusterer.labels()
    testcase.assertEqual(len(labels), clusterer.sample_count)

    active_ids = {info.cluster_id for info in clusterer.clusters()}
    member_counts = {cluster_id: 0 for cluster_id in active_ids}
    seen_samples: set[object] = set()

    for sample_id, cluster_id in labels.items():
        resolved = clusterer.resolve_cluster_id(cluster_id)
        testcase.assertIn(resolved, active_ids)
        member_counts[resolved] += 1
        testcase.assertNotIn(sample_id, seen_samples)
        seen_samples.add(sample_id)

    for info in clusterer.clusters():
        testcase.assertEqual(info.member_count, member_counts[info.cluster_id])
        testcase.assertEqual(len(clusterer.cluster_members(info.cluster_id)), info.member_count)

    peak = clusterer.historical_peak_clusters
    limit = math.floor(peak * 1.2 + 1e-12)
    testcase.assertLessEqual(clusterer.resident_cluster_count, limit)
    testcase.assertLessEqual(
        clusterer.resident_cluster_count, peak * 1.2 + 1e-12
    )
    testcase.assertTrue(clusterer.within_peak_budget())

    event_sequences = [event.sequence for event in clusterer.lineage_events()]
    testcase.assertEqual(event_sequences, sorted(event_sequences))
    testcase.assertEqual(len(event_sequences), len(set(event_sequences)))


class BasicIdentityTests(unittest.TestCase):
    def test_assigns_stable_ids_and_keeps_old_labels(self) -> None:
        clusterer = StableClusterer(radius=1.0)
        first = clusterer.add((0.0, 0.0), "a")
        second = clusterer.add((0.1, 0.1), "b")
        far = clusterer.add((5.0, 5.0), "f")

        self.assertEqual(first.cluster_id, "cluster-000001")
        self.assertEqual(second.cluster_id, "cluster-000001")
        self.assertEqual(far.cluster_id, "cluster-000002")
        self.assertEqual(
            clusterer.labels(),
            {"a": "cluster-000001", "b": "cluster-000001", "f": "cluster-000002"},
        )

        before = clusterer.labels()
        clusterer.add((0.05, -0.04), "later-near")
        clusterer.add((-4.0, 4.0), "later-far")
        after = clusterer.labels()
        for sample_id, cluster_id in before.items():
            self.assertEqual(after[sample_id], cluster_id)

        assert_invariants(self, clusterer)

    def test_duplicate_sample_is_idempotent(self) -> None:
        clusterer = StableClusterer(radius=1.0)
        vector = (0.2, -0.3)
        first = clusterer.add(vector, "same")
        second = clusterer.add(vector, "same")

        self.assertTrue(second.duplicate)
        self.assertEqual(first.cluster_id, second.cluster_id)
        self.assertEqual(clusterer.sample_count, 1)
        self.assertEqual(clusterer.cluster_info(first.cluster_id).member_count, 1)

        with self.assertRaises(DuplicateSampleError):
            clusterer.add((0.9, 0.9), "same")

    def test_validates_vectors(self) -> None:
        clusterer = StableClusterer(radius=1.0)
        clusterer.add((0.0, 1.0), "ok")

        with self.assertRaises(InvalidVectorError):
            clusterer.add((1.0, 2.0, 3.0), "wrong-dim")
        with self.assertRaises(InvalidVectorError):
            clusterer.add((float("nan"), 1.0), "nan")
        with self.assertRaises(InvalidVectorError):
            clusterer.add((float("inf"), 1.0), "inf")
        with self.assertRaises(InvalidVectorError):
            clusterer.add((), "empty")

    def test_cosine_metric_uses_direction(self) -> None:
        clusterer = StableClusterer(radius=0.2, metric="cosine")
        clusterer.add((1.0, 0.0), "east")
        close_east = clusterer.add((0.99, 0.01), "east-near")
        clusterer.add((0.0, 1.0), "north")

        self.assertEqual(close_east.cluster_id, "cluster-000001")
        self.assertEqual(clusterer.resident_cluster_count, 2)
        with self.assertRaises(InvalidVectorError):
            StableClusterer(metric="cosine").add((0.0, 0.0), "zero")

    def test_optional_hard_cluster_cap_routes_to_nearest(self) -> None:
        clusterer = StableClusterer(radius=0.1, max_clusters=1)
        clusterer.add((0.0, 0.0), "a")
        assignment = clusterer.add((10.0, 0.0), "b")
        clusterer.add((20.0, 0.0), "c")

        self.assertEqual(assignment.action, "budget-assigned")
        self.assertEqual(clusterer.resident_cluster_count, 1)
        self.assertEqual(set(clusterer.labels().values()), {"cluster-000001"})
        assert_invariants(self, clusterer)


class ReorderStabilityTests(unittest.TestCase):
    def test_partition_is_invariant_to_arrival_order(self) -> None:
        stream = make_blob_stream(seed=31, cluster_count=6, samples_per_cluster=28)
        reference = StableClusterer(radius=2.0)
        for sample_id, vector in stream:
            reference.add(vector, sample_id)
        expected = partition_signature(reference.labels())
        self.assertEqual(len(expected), 6)
        self.assertEqual(sorted(len(group) for group in expected), [28] * 6)

        for trial in range(16):
            rng = random.Random(5000 + trial)
            reordered = stream[:]
            rng.shuffle(reordered)
            clusterer = StableClusterer(radius=2.0)
            for sample_id, vector in reordered:
                clusterer.add(vector, sample_id)
            self.assertEqual(
                partition_signature(clusterer.labels()),
                expected,
                msg=f"partition changed for permutation trial {trial}",
            )
            assert_invariants(self, clusterer)

        reversed_stream = list(reversed(stream))
        reversed_clusterer = StableClusterer(radius=2.0)
        for sample_id, vector in reversed_stream:
            reversed_clusterer.add(vector, sample_id)
        self.assertEqual(partition_signature(reversed_clusterer.labels()), expected)


class LineageOperationTests(unittest.TestCase):
    def test_merge_keeps_oldest_identity_and_aliases(self) -> None:
        stream = make_blob_stream(seed=41, cluster_count=2, samples_per_cluster=20, dimension=4, spacing=8.0)
        clusterer = StableClusterer(radius=1.5)
        for sample_id, vector in stream:
            clusterer.add(vector, sample_id)

        infos = clusterer.clusters()
        self.assertEqual(len(infos), 2)
        first_id, second_id = infos[0].cluster_id, infos[1].cluster_id
        before = clusterer.labels()

        result = clusterer.merge_clusters([second_id, first_id], reason="test")

        self.assertEqual(result.survivor_id, first_id)
        self.assertEqual(result.merged_ids, (second_id,))
        self.assertEqual(len(result.moved_sample_ids), 20)
        self.assertEqual(clusterer.resolve_cluster_id(second_id), first_id)
        self.assertEqual(clusterer.resident_cluster_count, 1)
        self.assertTrue(all(cluster_id == first_id for cluster_id in clusterer.labels().values()))

        right_sample = "c1-s0"
        assignment = clusterer.get_assignment(right_sample)
        self.assertEqual(assignment.cluster_id, first_id)
        self.assertEqual(assignment.original_cluster_id, second_id)
        self.assertEqual(before[right_sample], second_id)

        merge_events = [event for event in clusterer.lineage_events() if event.kind == "merge"]
        self.assertEqual(len(merge_events), 1)
        self.assertEqual(merge_events[0].cluster_id, first_id)
        self.assertIn(second_id, merge_events[0].related_ids)
        assert_invariants(self, clusterer)

        with self.assertRaises(Exception):
            clusterer.merge_clusters([first_id])

    def test_split_preserves_anchor_identity_and_links_child(self) -> None:
        rng = random.Random(53)
        clusterer = StableClusterer(radius=4.0)
        samples: list[tuple[str, tuple[float, ...]]] = []
        for index in range(18):
            samples.append((f"left-{index}", (rng.gauss(0.0, 0.08), rng.gauss(0.0, 0.08))))
        for index in range(18):
            samples.append((f"right-{index}", (3.2 + rng.gauss(0.0, 0.08), rng.gauss(0.0, 0.08))))
        for sample_id, vector in samples:
            clusterer.add(vector, sample_id)

        self.assertEqual(clusterer.resident_cluster_count, 1)
        original_id = clusterer.clusters()[0].cluster_id
        result = clusterer.split_cluster(original_id, k=2)

        self.assertEqual(result.retained_id, original_id)
        self.assertEqual(len(result.child_ids), 1)
        child_id = result.child_ids[0]
        info = clusterer.cluster_info(original_id)
        self.assertEqual(info.children, (child_id,))
        self.assertEqual(clusterer.cluster_info(child_id).parent_id, original_id)

        labels = clusterer.labels()
        self.assertTrue(all(labels[f"left-{index}"] == original_id for index in range(18)))
        self.assertTrue(all(labels[f"right-{index}"] == child_id for index in range(18)))
        self.assertEqual(clusterer.get_assignment("left-0").original_cluster_id, original_id)
        self.assertEqual(clusterer.get_assignment("right-0").original_cluster_id, original_id)

        split_event = [event for event in clusterer.lineage_events() if event.kind == "split"][-1]
        self.assertEqual(split_event.cluster_id, original_id)
        self.assertEqual(split_event.related_ids, (child_id,))
        assert_invariants(self, clusterer)

        merged = clusterer.merge_clusters([original_id, child_id])
        self.assertEqual(merged.survivor_id, original_id)
        self.assertEqual(clusterer.resolve_cluster_id(child_id), original_id)
        self.assertEqual(clusterer.resident_cluster_count, 1)
        assert_invariants(self, clusterer)

    def test_split_rejects_singleton(self) -> None:
        clusterer = StableClusterer(radius=0.1)
        clusterer.add((0.0, 0.0), "only")
        cluster_id = clusterer.clusters()[0].cluster_id
        with self.assertRaises(Exception):
            clusterer.split_cluster(cluster_id, k=2)


class FuzzAndBudgetTests(unittest.TestCase):
    def test_random_arrivals_merges_and_splits_keep_invariants(self) -> None:
        stream = make_blob_stream(seed=71, cluster_count=8, samples_per_cluster=14, dimension=5)
        clusterer = StableClusterer(radius=1.8)
        for sample_id, vector in stream:
            clusterer.add(vector, sample_id)
        assert_invariants(self, clusterer)

        rng = random.Random(91)
        next_sample = 0
        for step in range(120):
            operation = step % 3
            if operation == 0:
                cluster_index = rng.randrange(8)
                center = [0.0] * 5
                center[0] = (cluster_index % 3) * 4.0
                center[1] = (cluster_index // 3) * 4.0
                vector = tuple(value + rng.gauss(0.0, 0.18) for value in center)
                clusterer.add(vector, f"fuzz-{next_sample}")
                next_sample += 1
            elif operation == 1 and clusterer.resident_cluster_count >= 2:
                ids = [info.cluster_id for info in clusterer.clusters()]
                first, second = rng.sample(ids, 2)
                clusterer.merge_clusters([first, second], reason="fuzz")
            else:
                candidates = [
                    info.cluster_id
                    for info in clusterer.clusters()
                    if info.member_count >= 4
                ]
                if candidates:
                    cluster_id = rng.choice(candidates)
                    count = clusterer.cluster_info(cluster_id).member_count
                    k = rng.randint(2, min(4, count))
                    clusterer.split_cluster(cluster_id, k=k)
            assert_invariants(self, clusterer)

        stats = clusterer.stats()
        self.assertGreater(stats["lineage_events"], 20)

    def test_resident_count_stays_within_peak_ratio_script(self) -> None:
        rng = random.Random(101)
        clusterer = StableClusterer(radius=0.8)
        peak_clusters = 12
        for cluster_index in range(peak_clusters):
            center_x = cluster_index * 10.0
            for sample_index in range(4):
                vector = (
                    center_x + rng.gauss(0.0, 0.05),
                    rng.gauss(0.0, 0.05),
                )
                clusterer.add(vector, f"peak-{cluster_index}-{sample_index}")

        self.assertEqual(clusterer.historical_peak_clusters, peak_clusters)
        self.assertEqual(clusterer.resident_cluster_count, peak_clusters)

        ids = [info.cluster_id for info in clusterer.clusters()]
        for group_start in range(0, peak_clusters, 4):
            clusterer.merge_clusters(ids[group_start:group_start + 4])
        self.assertEqual(clusterer.resident_cluster_count, 3)

        for info in clusterer.clusters():
            clusterer.split_cluster(info.cluster_id, k=4)
        self.assertEqual(clusterer.resident_cluster_count, 12)
        self.assertLessEqual(
            clusterer.resident_cluster_count,
            math.floor(peak_clusters * 1.2 + 1e-12),
        )
        assert_invariants(self, clusterer)

    def test_integer_ratio_boundary_uses_floor(self) -> None:
        clusterer = StableClusterer(radius=0.01)
        for index in range(11):
            clusterer.add((float(index),), f"peak-{index}")

        self.assertEqual(clusterer.historical_peak_clusters, 11)
        self.assertEqual(clusterer.resident_cluster_count, 11)
        self.assertEqual(clusterer.peak_cluster_limit(), 13)
        self.assertTrue(clusterer.within_peak_budget())


class LatencyTests(unittest.TestCase):
    def test_single_update_p99_is_below_50_ms(self) -> None:
        rng = random.Random(113)
        dimension = 64
        cluster_count = 16
        centers = [
            [rng.uniform(-6.0, 6.0) for _ in range(dimension)]
            for _ in range(cluster_count)
        ]
        clusterer = StableClusterer(radius=4.0)
        for cluster_index, center in enumerate(centers):
            for sample_index in range(12):
                vector = tuple(value + rng.gauss(0.0, 0.2) for value in center)
                clusterer.add(vector, f"warm-{cluster_index}-{sample_index}")

        latencies_ms: list[float] = []
        for index in range(600):
            center = centers[index % cluster_count]
            vector = tuple(value + rng.gauss(0.0, 0.2) for value in center)
            started = time.perf_counter_ns()
            clusterer.add(vector, f"latency-{index}")
            latencies_ms.append((time.perf_counter_ns() - started) / 1_000_000.0)

        latencies_ms.sort()
        p99 = latencies_ms[int(math.ceil(0.99 * len(latencies_ms))) - 1]
        self.assertLess(p99, 50.0, msg=f"p99 update latency was {p99:.3f} ms")
        self.assertLess(max(latencies_ms), 50.0)
        self.assertEqual(clusterer.resident_cluster_count, cluster_count)


class ConcurrencyTests(unittest.TestCase):
    def test_concurrent_arrivals_are_complete_and_consistent(self) -> None:
        import threading

        clusterer = StableClusterer(radius=2.0)

        def worker(worker_index: int) -> None:
            rng = random.Random(200 + worker_index)
            for index in range(100):
                vector = (rng.gauss(worker_index, 0.25), rng.gauss(index / 100.0, 0.1))
                clusterer.add(vector, f"w{worker_index}-s{index}")

        threads = [threading.Thread(target=worker, args=(index,)) for index in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

        self.assertEqual(clusterer.sample_count, 400)
        assert_invariants(self, clusterer)


if __name__ == "__main__":
    unittest.main(verbosity=2)
