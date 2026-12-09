import unittest

from async_param_service import (
    DuplicateUpdateError,
    EpochExpiredError,
    ParameterServer,
    RollbackRejectedError,
    StaleUpdateError,
    vector,
)


class ServerGateTests(unittest.TestCase):
    def test_strict_staleness_zero_rejects_any_older_base(self):
        server = ParameterServer(vector(size=4), staleness=0)
        first = server.snapshot()
        server.push_delta("a", first.epoch, first.version, [1, 1, 1, 1])
        with self.assertRaises(StaleUpdateError):
            server.push_delta("b", first.epoch, first.version, [1, 1, 1, 1])

    def test_staleness_boundary_accepted_then_rejected(self):
        server = ParameterServer(vector(size=2), staleness=2)
        base = server.snapshot()
        for index in range(2):
            snap = server.snapshot()
            server.push_delta(index, snap.epoch, snap.version, [0, 0])
        # Current version is 2; base version 0 is exactly at the bound.
        epoch, version = server.push_delta(
            "boundary", base.epoch, base.version, [1.0, -1.0]
        )
        self.assertEqual(version, 3)
        with self.assertRaises(StaleUpdateError):
            server.push_delta("over", base.epoch, base.version, [1, 1])

    def test_duplicate_update_applied_exactly_once(self):
        server = ParameterServer(vector(size=3, fill=1.0), staleness=4)
        snap = server.snapshot()
        server.push_delta("once", snap.epoch, snap.version, [1, 2, 3])
        with self.assertRaises(DuplicateUpdateError):
            server.push_delta("once", snap.epoch, snap.version, [1, 2, 3])
        self.assertEqual(list(server.current()[2]), [2.0, 3.0, 4.0])
        self.assertEqual(server.metrics.duplicates_rejected, 1)
        self.assertEqual(server.metrics.applied, 1)

    def test_full_write_rollback_is_blocked_and_params_preserved(self):
        server = ParameterServer(vector(size=3), staleness=4)
        stale_snapshot = server.snapshot()
        fresh = server.snapshot()
        server.push_delta(
            "advance", fresh.epoch, fresh.version, [5, 5, 5]
        )
        with self.assertRaises(RollbackRejectedError):
            server.push_full(
                "rollback",
                stale_snapshot.epoch,
                stale_snapshot.version,
                [-9.0, -9.0, -9.0],
            )
        self.assertEqual(list(server.current()[2]), [5.0, 5.0, 5.0])
        self.assertEqual(server.metrics.rollbacks_rejected, 1)

    def test_epoch_switch_invalidates_old_updates(self):
        server = ParameterServer(vector(size=3, fill=1.0), staleness=4)
        old = server.snapshot()
        new_epoch = server.switch_epoch(vector(size=3, fill=7.0))
        self.assertEqual(new_epoch, 1)
        with self.assertRaises(EpochExpiredError):
            server.push_delta(
                "old-epoch", old.epoch, old.version, [2.0, 2.0, 2.0]
            )
        self.assertEqual(list(server.current()[2]), [7.0, 7.0, 7.0])
        self.assertEqual(server.metrics.epoch_rejected, 1)

    def test_replay_cache_evicts_only_old_identities(self):
        server = ParameterServer(vector(size=4), staleness=1)
        for index in range(50):
            snap = server.snapshot()
            server.push_delta(index, snap.epoch, snap.version, [0, 0, 0, 0])
        # Recent identities still dedupe correctly.
        with self.assertRaises(DuplicateUpdateError):
            snap = server.snapshot()
            server.push_delta(49, snap.epoch, snap.version, [1, 1, 1, 1])

    def test_memory_always_within_twice_active_params(self):
        for dim in (3, 8, 64):
            server = ParameterServer(vector(size=dim), staleness=4)
            for index in range(500):
                snap = server.snapshot()
                server.push_delta(index, snap.epoch, snap.version, [0] * dim)
                self.assertTrue(server.within_memory_budget())


if __name__ == "__main__":
    unittest.main()
