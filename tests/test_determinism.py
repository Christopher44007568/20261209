"""Headline requirement: identical advance/skip trace and optimizer snapshots
under 2, 4 and 8 nodes, plus safe handling of the four stress scenarios."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from scale_control.checkpoint import load_json, save_json_atomic
from scale_control.dtypes import FP16_MIN_SUBNORMAL
from scale_control.scenario import (
    EVENT_DROPOUT,
    EVENT_TINY,
    EVENT_ZERO,
    build_schedule,
)
from scale_control.trainer import compare_topologies, run_topologies


SCHEDULE = build_schedule(length=120, seed=20261209,
                          drop_rounds=(9, 31, 68, 104))
DIMENSION = 24


class TestTopologyDeterminism(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.results = run_topologies(
            SCHEDULE, DIMENSION, world_sizes=(2, 4, 8),
            policy="adaptive", lr=0.01, momentum=0.9,
            kernel_mode="exact", record_snapshots=True,
        )
        cls.comparison = compare_topologies(cls.results)

    def test_comparison_reports_identical(self):
        self.assertTrue(self.comparison["traces_identical"],
                        self.comparison["mismatches"])
        self.assertTrue(self.comparison["snapshots_identical"],
                        self.comparison["mismatches"])
        self.assertTrue(self.comparison["all_identical"])

    def test_decision_signatures_exactly_equal(self):
        signatures = {n: result.decision_signature() for n, result in self.results.items()}
        self.assertEqual(signatures[2], signatures[4])
        self.assertEqual(signatures[2], signatures[8])

    def test_skip_positions_identical(self):
        skip_sets = {n: result.skip_positions() for n, result in self.results.items()}
        self.assertEqual(skip_sets[2], skip_sets[4])
        self.assertEqual(skip_sets[2], skip_sets[8])
        # The scripted dropout positions are always skip_dropout rounds.
        for dropout_round in (9, 31, 68, 104):
            for result in self.results.values():
                record = result.trace[dropout_round]
                self.assertEqual(record.action, "skip_dropout")
                self.assertFalse(record.membership_ok)

    def test_final_parameters_bitwise_equal(self):
        params = {n: result.final_params for n, result in self.results.items()}
        self.assertEqual(params[2], params[4])
        self.assertEqual(params[2], params[8])
        self.assertEqual(len(params[2]), DIMENSION)
        self.assertTrue(all(isinstance(value, float) for value in params[2]))

    def test_optimizer_snapshots_exactly_equal(self):
        snapshots = {n: result.snapshot_signature() for n, result in self.results.items()}
        self.assertEqual(snapshots[2], snapshots[4])
        self.assertEqual(snapshots[2], snapshots[8])
        # Each snapshot carries the full optimizer state (params + momentum).
        final_snap = self.results[8].snapshots[-1]
        self.assertEqual(len(final_snap["optimizer"]["params"]), DIMENSION)
        self.assertEqual(len(final_snap["optimizer"]["velocity"]), DIMENSION)
        self.assertEqual(final_snap["optimizer"]["step_count"],
                        self.results[8].metrics["commits"])

    def test_all_controller_replicas_in_lockstep(self):
        for size, result in self.results.items():
            self.assertEqual(result.lockstep_violations, [])
            self.assertEqual(result.metrics["lockstep_violations"], 0)

    def test_one_barrier_per_round_and_no_extra_syncs(self):
        for result in self.results.values():
            self.assertEqual(result.metrics["sync_barriers"], len(SCHEDULE))
            # One membership barrier per round; the control decision itself is
            # derived from the single gradient all-reduce (plus shard merge).
            self.assertGreaterEqual(result.metrics["collective_reductions"],
                                   len(SCHEDULE) - 4)


class TestDropoutTransaction(unittest.TestCase):
    def test_dropout_round_mutates_nothing(self):
        results = run_topologies(
            SCHEDULE, DIMENSION, world_sizes=(4,), policy="adaptive",
            lr=0.01, momentum=0.9, kernel_mode="exact", record_snapshots=True,
        )
        result = results[4]
        for dropout_round in (9, 31, 68, 104):
            before = result.snapshots[dropout_round - 1]
            after = result.snapshots[dropout_round]
            self.assertEqual(after["action"], "skip_dropout")
            self.assertEqual(after["controller"], before["controller"])
            self.assertEqual(after["optimizer"]["params"], before["optimizer"]["params"])
            self.assertEqual(after["optimizer"]["velocity"], before["optimizer"]["velocity"])
            self.assertEqual(after["kernel"], before["kernel"])

    def test_dropped_node_state_cannot_pollute_trace(self):
        # Two independent N=4 replays with different dropout victim selection
        # (default victim = round % N is fixed per mesh; here we swap the
        # victim via drop_schedule) must still produce the same decision trace.
        from scale_control.collectives import DeterministicMesh
        from scale_control.trainer import DistributedStressRunner

        class SwappedMesh(DeterministicMesh):
            def absent_ranks(self, round_index):
                absent = set(super().absent_ranks(round_index))
                if round_index in (9, 31, 68, 104):
                    absent = {3 - (round_index % 4)}
                return tuple(sorted(absent))

        runner_a = DistributedStressRunner(
            SCHEDULE, DIMENSION, world_size=4, record_snapshots=False,
        )
        runner_b = DistributedStressRunner(
            SCHEDULE, DIMENSION, world_size=4, record_snapshots=False,
        )
        runner_b.mesh = SwappedMesh(4, drop_rounds=(9, 31, 68, 104))
        result_a = runner_a.run()
        result_b = runner_b.run()
        self.assertEqual(result_a.decision_signature(), result_b.decision_signature())


class TestStressEvents(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = run_topologies(
            SCHEDULE, DIMENSION, world_sizes=(4,), policy="adaptive",
            lr=0.01, momentum=0.0, kernel_mode="exact", record_snapshots=False,
        )[4]
        cls.spec_by_round = {spec.index: spec for spec in SCHEDULE}

    def test_all_four_stress_scenarios_present(self):
        counts = self.result.event_counts()
        for event in ("zero", "tiny", "spike", "dropout"):
            self.assertGreater(counts.get(event, 0), 0)

    def test_zero_rounds_all_commit(self):
        for record in self.result.trace:
            if record.event == EVENT_ZERO:
                self.assertEqual(record.action, "commit")
                self.assertTrue(record.zero)
                self.assertEqual(record.gmax, 0.0)

    def test_tiny_rounds_commit_and_are_not_erased(self):
        for record in self.result.trace:
            if record.event == EVENT_TINY:
                self.assertEqual(record.action, "commit")
                self.assertTrue(record.tiny)
                magnitude = self.spec_by_round[record.round].magnitude
                scaled = magnitude * (2.0 ** record.used_exp)
                # The scaled tiny update remains representable in FP16
                # (subnormal floor at worst) -- the scale never erases it.
                self.assertGreaterEqual(scaled, FP16_MIN_SUBNORMAL * 0.99)

    def test_spike_rounds_are_skipped_or_committed_safely(self):
        for record in self.result.trace:
            if record.event == "spike":
                self.assertIn(record.action, ("commit", "skip_overflow"))
                if record.action == "skip_overflow":
                    self.assertEqual(record.next_exp, record.used_exp - 1)

    def test_no_lockstep_violations(self):
        self.assertEqual(self.result.lockstep_violations, [])


class TestFp16KernelTopologyInvariance(unittest.TestCase):
    def test_real_fp16_cast_path_identical_across_nodes(self):
        schedule = build_schedule(length=64, seed=77, drop_rounds=(7, 40))
        results = run_topologies(
            schedule, 32, world_sizes=(2, 4, 8), policy="adaptive",
            lr=0.01, momentum=0.0, kernel_mode="fp16", compensate=False,
            record_snapshots=True,
        )
        comparison = compare_topologies(results)
        self.assertTrue(comparison["all_identical"], comparison["mismatches"])
        self.assertEqual(results[2].final_params, results[8].final_params)
        # Every data round performed exactly one FP16 cast in each replica
        # run (casts happen in the single shared execution path of the runner).
        data_rounds = sum(1 for record in results[8].trace
                          if record.action != "skip_dropout")
        self.assertEqual(results[8].metrics["kernel_casts"], data_rounds)


class TestSnapshotPersistence(unittest.TestCase):
    def test_snapshots_serialize_identically_across_topologies(self):
        results = run_topologies(
            SCHEDULE, DIMENSION, world_sizes=(2, 4, 8), policy="adaptive",
            lr=0.01, momentum=0.9, kernel_mode="exact", record_snapshots=True,
        )
        with tempfile.TemporaryDirectory() as tmp:
            paths = {}
            for size, result in results.items():
                bundle = result.snapshots[-1]
                path = Path(tmp) / f"snapshot_{size}.json"
                save_json_atomic(path, bundle)
                paths[size] = load_json(path)
            projections = []
            for size in (2, 4, 8):
                bundle = paths[size]
                projections.append({
                    "round": bundle["round"],
                    "controller": bundle["controller"],
                    "optimizer": bundle["optimizer"],
                    "kernel": bundle["kernel"],
                })
            self.assertEqual(projections[0], projections[1])
            self.assertEqual(projections[0], projections[2])
            # JSON must be strict, parseable and contain no NaN/Inf tokens.
            raw = (Path(tmp) / "snapshot_8.json").read_text(encoding="utf-8")
            self.assertNotIn("NaN", raw)
            self.assertNotIn("Infinity", raw)
            json.loads(raw)


if __name__ == "__main__":
    unittest.main()
