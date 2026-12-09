"""Recovery contract: empty-dir independence, deadline, integrity, late jobs."""

from __future__ import annotations

import array
import json
import tempfile
import time
import unittest
from pathlib import Path

from snapmerge import (
    SnapshotSynchronizer,
    TensorRole,
    TensorSpec,
    recover,
    write_snapshot,
)
from snapmerge.cli import load_merged_tensors
from snapmerge.snapshot import MANIFEST_NAME

SPECS = [TensorSpec("w", TensorRole.PARAMETER)]


class RecoveryTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())

    def _snapshot(self, member, version, count):
        path = self.tmp / f"src-{member}-{version}"
        write_snapshot(
            path, member_id=member, version=version, sample_count=count,
            tensors={"w": array.array("d", [float(version), float(count)])},
        )
        return path

    def test_recovery_runs_in_empty_dir(self):
        self._snapshot("a", 1, 4)
        self._snapshot("b", 1, 6)
        out = self.tmp / "recovered"
        result, report = recover(out, [self.tmp], specs=SPECS)
        self.assertTrue((out / MANIFEST_NAME).is_file())
        self.assertTrue((out / "recovery.json").is_file())
        self.assertEqual(report.member_count, 2)
        back = load_merged_tensors(out)
        self.assertEqual(result.total_sample_count, 10)
        self.assertEqual(back["w"][0], 1.0)
        self.assertAlmostEqual(back["w"][1], 5.2, places=12)

    def test_nonempty_output_rejected(self):
        self._snapshot("a", 1, 4)
        out = self.tmp / "recovered"
        out.mkdir()
        (out / "leftover.txt").write_text("stale", encoding="utf-8")
        with self.assertRaises(Exception):
            recover(out, [self.tmp], specs=SPECS)

    def test_deadline_enforced(self):
        self._snapshot("a", 1, 4)
        out = self.tmp / "recovered"
        with self.assertRaises(TimeoutError):
            recover(out, [self.tmp], specs=SPECS, deadline_seconds=0.0)

    def test_recovery_well_under_ten_seconds(self):
        for member in range(12):
            self._snapshot(f"m{member}", 1, member + 1)
        out = self.tmp / "recovered"
        _, report = recover(out, [self.tmp], specs=SPECS,
                            deadline_seconds=10.0)
        self.assertLess(report.elapsed_seconds, 10.0)

    def test_tampered_tensor_is_rejected(self):
        good = self._snapshot("a", 1, 4)
        bad = self._snapshot("b", 1, 6)
        tensor_file = next((bad / "tensors").iterdir())
        raw = bytearray(tensor_file.read_bytes())
        raw[-1] ^= 0xFF
        tensor_file.write_bytes(bytes(raw))
        out = self.tmp / "recovered"
        result, _ = recover(out, [self.tmp], specs=SPECS)
        self.assertEqual(result.member_count, 1)
        self.assertEqual(result.included[0].member_id, "a")

    def test_late_job_can_join_before_recovery(self):
        early = self._snapshot("a", 1, 5)
        out = self.tmp / "recovered"

        # First recovery with one member.
        r1, rep1 = recover(out, [self.tmp], specs=SPECS)
        self.assertEqual(rep1.member_count, 1)

        # A late member finishes; a fresh recovery in a new empty dir sees it.
        late = self._snapshot("late", 1, 15)
        out2 = self.tmp / "recovered-2"
        r2, rep2 = recover(out2, [self.tmp], specs=SPECS)
        self.assertEqual(rep2.member_count, 2)
        # Second element holds each member's sample count (a=5, late=15).
        back2 = load_merged_tensors(out2)
        self.assertAlmostEqual(back2["w"][1],
                               (5.0 * 5.0 + 15.0 * 15.0) / 20.0, places=12)


if __name__ == "__main__":
    unittest.main()
