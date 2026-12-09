"""Correctness of the sample-weighted merge against an independent reference."""

from __future__ import annotations

import array
import tempfile
import unittest
from pathlib import Path

from snapmerge import (
    SnapshotSynchronizer,
    TensorRole,
    TensorSpec,
    max_abs_diff,
    write_snapshot,
)
from tests.refutil import make_tensors, new_rng, reference_weighted_mean

TOL = 1e-10
SPECS = [
    TensorSpec("w", TensorRole.PARAMETER),
    TensorSpec("momentum", TensorRole.MOMENTUM),
    TensorSpec("ema", TensorRole.EMA),
]
NAMES = [spec.name for spec in SPECS]


class MergeCorrectnessTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())

    def _write(self, member, version, count, tensors):
        path = self.tmp / f"{member}-v{version}-{count}"
        write_snapshot(path, member_id=member, version=version,
                       sample_count=count, tensors=tensors)
        return path

    def test_weighted_mean_matches_reference(self):
        rng = new_rng(7)
        members = ["m0", "m1", "m2", "m3"]
        records = []
        for index, member in enumerate(members):
            count = 10 * (index + 1) + 3
            tensors = make_tensors(rng, NAMES, length=256)
            self._write(member, 1, count, tensors)
            records.append(
                {"member_id": member, "version": 1,
                 "sample_count": count, "tensors": tensors}
            )

        sync = SnapshotSynchronizer(SPECS)
        for child in sorted(self.tmp.iterdir(), reverse=True):
            sync.ingest_directory(child)
        result = sync.merge()
        expected, total, _ = reference_weighted_mean(records)

        self.assertEqual(result.total_sample_count, total)
        for name in NAMES:
            self.assertLess(max_abs_diff(result.tensors[name], expected[name]), TOL)

    def test_hand_uneven_cardinality(self):
        # Small and large shards: weighting must follow samples, not members.
        a = {n: array.array("d", [100.0] * 8) for n in NAMES}
        b = {n: array.array("d", [0.0] * 8) for n in NAMES}
        self._write("a", 1, 1, a)
        self._write("b", 1, 99, b)
        result = SnapshotSynchronizer(SPECS)
        for child in self.tmp.iterdir():
            result.ingest_directory(child)
        merged = result.merge()
        for name in NAMES:
            self.assertAlmostEqual(merged.tensors[name][0], 1.0, places=12)

    def test_momentum_and_ema_are_weighted_too(self):
        rng = new_rng(11)
        records = []
        for member, count in [("alpha", 5), ("beta", 15), ("gamma", 30)]:
            tensors = make_tensors(rng, NAMES, length=128)
            self._write(member, 2, count, tensors)
            records.append(
                {"member_id": member, "version": 2,
                 "sample_count": count, "tensors": tensors}
            )
        sync = SnapshotSynchronizer(SPECS)
        for child in self.tmp.iterdir():
            sync.ingest_directory(child)
        result = sync.merge()
        expected, _, _ = reference_weighted_mean(records)
        for role_name in ("w", "momentum", "ema"):
            self.assertLess(
                max_abs_diff(result.tensors[role_name], expected[role_name]), TOL
            )

    def test_order_independence(self):
        rng = new_rng(21)
        paths = []
        for member in ["c", "a", "b", "d"]:
            tensors = make_tensors(rng, NAMES, length=64)
            count = rng.randint(1, 50)
            paths.append(self._write(member, 1, count, tensors))

        def run(order):
            sync = SnapshotSynchronizer(SPECS)
            for path in order:
                sync.ingest_directory(path)
            return sync.merge()

        first = run(paths)
        second = run(list(reversed(paths)))
        for name in NAMES:
            self.assertEqual(
                list(first.tensors[name]), list(second.tensors[name])
            )


if __name__ == "__main__":
    unittest.main()
