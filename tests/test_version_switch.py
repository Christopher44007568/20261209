import unittest

from async_param_service import (
    EpochExpiredError,
    IntegrityGuard,
    ParameterServer,
    RollbackRejectedError,
    vector,
)


class VersionSwitchTests(unittest.TestCase):
    def test_switch_clears_replay_and_rejects_old_epoch(self):
        server = ParameterServer(vector(size=8, fill=1.0), staleness=4)
        old_snapshot = server.snapshot()
        server.push_delta(
            "old", old_snapshot.epoch, old_snapshot.version, [1] * 8
        )
        server.switch_epoch(vector(size=8, fill=5.0))
        self.assertEqual(server.replay_size(), 0)
        with self.assertRaises(EpochExpiredError):
            server.push_delta(
                "old", old_snapshot.epoch, old_snapshot.version, [1] * 8
            )
        # Identity reuse in the new epoch is valid after cache invalidation.
        fresh = server.snapshot()
        epoch, _ = server.push_delta(
            "old", fresh.epoch, fresh.version, [0.5] * 8
        )
        self.assertEqual(epoch, 1)

    def test_fallback_worker_cannot_write_stale_params(self):
        server = ParameterServer(vector(size=8), staleness=4)
        guard = IntegrityGuard()
        stale = server.snapshot()
        fresh = server.snapshot()
        server.push_delta(
            "main", fresh.epoch, fresh.version, [2] * 8
        )
        with self.assertRaises(RollbackRejectedError):
            server.push_full(
                "fallback",
                stale.epoch,
                stale.version,
                [-10.0] * 8,
            )
        with self.assertRaises(Exception):
            guard.record_rollback_attempt("fallback used stale base")
        self.assertFalse(guard.valid)
        self.assertEqual(list(server.current()[2]), [2.0] * 8)

    def test_snapshot_rollback_advances_epoch(self):
        server = ParameterServer(vector(size=8, fill=1.0), staleness=4)
        snap = server.snapshot()
        server.push_delta("x", snap.epoch, snap.version, [3] * 8)
        new_epoch = server.rollback_to_snapshot(snap)
        self.assertEqual(new_epoch, 1)
        self.assertEqual(list(server.current()[2]), [1.0] * 8)
        self.assertEqual(server.replay_size(), 0)


if __name__ == "__main__":
    unittest.main()
