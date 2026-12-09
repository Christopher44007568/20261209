import unittest

from async_param_service import (
    BoundedQueue,
    DuplicateUpdateError,
    IntegrityGuard,
    IntegrityViolationError,
    ParameterServer,
    run_threaded,
    vector,
)
from async_param_service.bounded import InFlightRegistry
from async_param_service.workload import FullBatchQuadratic


class BoundedBufferTests(unittest.TestCase):
    def test_in_flight_registry_blocks_at_capacity(self):
        registry = InFlightRegistry(2)
        registry.acquire("a")
        registry.acquire("b")
        self.assertEqual(len(registry), 2)
        with self.assertRaises(Exception):
            registry.acquire("c", timeout=0.05)
        registry.release("a")
        registry.acquire("c", timeout=0.05)
        self.assertEqual(registry.max_seen, 2)

    def test_bounded_queue_never_silently_drops(self):
        queue = BoundedQueue(2)
        queue.put(1)
        queue.put(2)
        self.assertTrue(queue.full())
        with self.assertRaises(Exception):
            queue.put(3, timeout=0.05)
        self.assertEqual(queue.stats["dropped"], 1)
        self.assertEqual(queue.get(), 1)


class ThreadedRunnerTests(unittest.TestCase):
    def test_all_updates_reconciled_with_duplicate_redelivery(self):
        workload = FullBatchQuadratic.create(dim=6, samples=12, seed=5)
        server = ParameterServer(vector(size=6, fill=0.2), staleness=2)
        guard = IntegrityGuard()
        stats = run_threaded(
            server,
            guard,
            workers=6,
            updates_per_worker=80,
            delta_fn=lambda worker_id, params: workload.delta(
                worker_id, 0, params
            ),
        )
        self.assertEqual(stats.applied, 6 * 80)
        self.assertTrue(guard.valid)
        self.assertTrue(server.within_memory_budget())
        self.assertLessEqual(stats.max_in_flight, 6)

    def test_duplicate_push_is_counted_not_accumulated(self):
        server = ParameterServer(vector(size=3), staleness=4)
        snap = server.snapshot()
        server.push_delta(
            "id", snap.epoch, snap.version, [3.0, 3.0, 3.0]
        )
        with self.assertRaises(DuplicateUpdateError):
            server.push_delta(
                "id", snap.epoch, snap.version, [3.0, 3.0, 3.0]
            )
        self.assertEqual(list(server.current()[2]), [3.0, 3.0, 3.0])

    def test_guard_detects_version_rollback(self):
        guard = IntegrityGuard()
        guard.record_application("a", 0, 1)
        with self.assertRaises(IntegrityViolationError):
            guard.record_application("b", 0, 1)
        self.assertFalse(guard.valid)


if __name__ == "__main__":
    unittest.main()
