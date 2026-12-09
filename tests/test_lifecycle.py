"""Ingest lifecycle: offline members, reconnects, duplicates, stale versions."""

from __future__ import annotations
import array
import json
import tempfile
import unittest
from pathlib import Path

from snapmerge import (
    NoValidSnapshotError,
    RejectReason,
    SnapshotSynchronizer,
    TensorRole,
    TensorSpec,
    write_snapshot,
)
from snapmerge.snapshot import MANIFEST_NAME
from tests.refutil import lifecycle_events, make_tensors, new_rng

SPECS = [TensorSpec("w", TensorRole.PARAMETER)]


class LifecycleTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())

    def _write(self, member, version, count=10, *, length=32):
        rng = new_rng(hash((member, version)) & 0xFFFF)
        tensors = make_tensors(rng, ["w"], length=length)
        path = self.tmp / f"{member}-v{version}"
        write_snapshot(path, member_id=member, version=version,
                       sample_count=count, tensors=tensors)
        return path

    def test_duplicate_version_enters_once(self):
        path = self._write("m1", 3)
        sync = SnapshotSynchronizer(SPECS)
        sync.ingest_directory(path)
        again = sync.ingest_directory(path)
        self.assertIsNone(again)
        self.assertEqual(len(sync.rejected), 1)
        self.assertEqual(sync.rejected[0].reason, RejectReason.DUPLICATE)
        result = sync.merge()
        self.assertEqual(result.member_count, 1)
        self.assertEqual(result.total_sample_count, 10)

    def test_reconnect_keeps_highest_version_only(self):
        v1 = self._write("m1", 1, count=10)
        v2 = self._write("m1", 2, count=20)
        v3 = self._write("m1", 3, count=30)
        sync = SnapshotSynchronizer(SPECS)
        # Arrive out of order: v2, v3, then a late v1.
        sync.ingest_directory(v2)
        sync.ingest_directory(v3)
        sync.ingest_directory(v1)
        result = sync.merge()
        self.assertEqual(result.version, 3)
        self.assertEqual(result.total_sample_count, 30)
        reasons = {item.reason for item in sync.rejected}
        self.assertIn(RejectReason.STALE_VERSION, reasons)

    def test_offline_member_simply_absent(self):
        self._write("online-a", 1)
        self._write("online-b", 1)
        sync = SnapshotSynchronizer(SPECS)
        for child in self.tmp.iterdir():
            sync.ingest_directory(child)
        result = sync.merge()
        self.assertEqual(sorted(sync.winning_members),
                         ["online-a", "online-b"])
        self.assertEqual(result.member_count, 2)

    def test_placeholder_snapshot_rejected(self):
        good = self._write("good", 1)
        placeholder = self.tmp / "ghost"
        placeholder.mkdir()
        with open(placeholder / MANIFEST_NAME, "w", encoding="utf-8") as h:
            json.dump(
                {"format": "snapmerge/1", "member_id": "ghost",
                 "version": 1, "sample_count": 1, "tensors": {}},
                h,
            )
        sync = SnapshotSynchronizer(SPECS)
        sync.ingest_directory(placeholder)
        sync.ingest_directory(good)
        self.assertEqual(sync.rejected[0].reason, RejectReason.PLACEHOLDER)
        result = sync.merge()
        self.assertEqual(result.member_count, 1)

    def test_stale_version_floor_rejected(self):
        old = self._write("m", 1)
        new = self._write("m", 4)
        sync = SnapshotSynchronizer(SPECS, min_version=3)
        sync.ingest_directory(old)
        sync.ingest_directory(new)
        reasons = [item.reason for item in sync.rejected]
        self.assertIn(RejectReason.STALE_VERSION, reasons)
        self.assertEqual(sync.merge().version, 4)

    def test_unknown_member_rejected(self):
        path = self._write("stranger", 1)
        sync = SnapshotSynchronizer(
            SPECS, known_members=frozenset({"trusted"})
        )
        sync.ingest_directory(path)
        self.assertEqual(sync.rejected[0].reason, RejectReason.UNKNOWN_MEMBER)
        with self.assertRaises(NoValidSnapshotError):
            sync.merge()

    def test_chaos_events_settle_to_reference(self):
        rng = new_rng(99)
        members = ["n1", "n2", "n3", "n4", "n5"]
        events = lifecycle_events(rng, members, [1, 2, 3, 4])
        records = []
        path_for = {}
        for member, version in events:
            if (member, version) not in path_for:
                count = 5 + version * 7
                path = self._write(member, version, count=count)
                tensors = make_tensors(new_rng(version * 131 + len(member)),
                                       ["w"], length=32)
                # Rewrite with deterministic tensors shared with the reference.
                write_snapshot(path, member_id=member, version=version,
                               sample_count=count, tensors=tensors)
                path_for[(member, version)] = (path, tensors, count)
        sync = SnapshotSynchronizer(SPECS)
        for member, version in events:
            path, _, _ = path_for[(member, version)]
            sync.ingest_directory(path)
        result = sync.merge()
        golden_records = [
            {"member_id": m, "version": v, "sample_count": c, "tensors": t}
            for (m, v), (_, t, c) in path_for.items()
        ]
        from tests.refutil import reference_weighted_mean
        expected, total, ordered = reference_weighted_mean(golden_records)
        self.assertEqual(result.total_sample_count, total)
        self.assertEqual(result.member_count, len(ordered))
        self.assertLess(
            max(abs(a - b) for a, b in zip(
                result.tensors["w"], expected["w"])),
            1e-10,
        )

    def test_malformed_manifest_rejected(self):
        bad = self.tmp / "broken"
        bad.mkdir()
        (bad / MANIFEST_NAME).write_text("{not json", encoding="utf-8")
        good = self._write("good", 1)
        sync = SnapshotSynchronizer(SPECS)
        sync.ingest_directory(bad)
        sync.ingest_directory(good)
        self.assertEqual(sync.rejected[0].reason, RejectReason.MALFORMED)
        self.assertEqual(sync.merge().member_count, 1)

    def test_no_admissible_snapshot_raises(self):
        ghost = self.tmp / "ghost"
        ghost.mkdir()
        with open(ghost / MANIFEST_NAME, "w", encoding="utf-8") as handle:
            json.dump(
                {"format": "snapmerge/1", "member_id": "ghost",
                 "version": 1, "sample_count": 1, "tensors": {}},
                handle,
            )
        sync = SnapshotSynchronizer(SPECS)
        sync.ingest_directory(ghost)
        with self.assertRaises(NoValidSnapshotError):
            sync.merge()

    def test_corrupt_snapshot_not_ledgered_then_repairs(self):
        path = self._write("m1", 1)
        tensor_file = next((path / "tensors").iterdir())
        raw = bytearray(tensor_file.read_bytes())
        raw[-1] ^= 0xFF
        tensor_file.write_bytes(bytes(raw))

        sync = SnapshotSynchronizer(SPECS)
        sync.ingest_directory(path)
        self.assertEqual(sync.rejected[0].reason, RejectReason.TENSOR_MISMATCH)

        # Repair the bytes and re-submit: the failed attempt must not have
        # consumed the (member, version) ledger entry.
        good = self._write("m1", 1)
        sync.ingest_directory(good)
        reasons = [item.reason for item in sync.rejected]
        self.assertNotIn(RejectReason.DUPLICATE, reasons)
        self.assertEqual(sync.merge().member_count, 1)


if __name__ == "__main__":
    unittest.main()
