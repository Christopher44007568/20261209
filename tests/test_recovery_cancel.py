import tempfile
import unittest
from pathlib import Path

from step_scheduler.acceptance import recovery_cancel_check
from step_scheduler.checkpoint import load_training_checkpoint
from step_scheduler import (
    AccumulationRule,
    ListEventSink,
    MicroBatchResult,
    SGDWeightDecay,
    ScheduleConfig,
    StepScheduler,
    save_training_checkpoint,
)


class RecoveryCancelTests(unittest.TestCase):
    def test_cancel_checkpoint_and_two_independent_recoveries_match_reference(self):
        with tempfile.TemporaryDirectory(prefix="step-scheduler-test-") as directory:
            report = recovery_cancel_check(Path(directory))
        self.assertTrue(report["passed"], report)
        self.assertLess(report["combined_relative_error"], 1e-6)
        self.assertLess(report["recovery_seconds_max"], 0.5)
        self.assertEqual(report["partial_updates"], 2)
        self.assertEqual(report["reference_updates"], 8)
        self.assertEqual(len(report["resume_attempts"]), 2)

    def test_repeated_checkpoint_load_does_not_advance_scheduler(self):
        config = ScheduleConfig(initial_lr=0.05, lr_milestones=(2,))
        rule = AccumulationRule.microbatches(2)
        parameters = [0.1, -0.2, 0.3]
        optimizer = SGDWeightDecay(parameters)
        sink = ListEventSink()
        scheduler = StepScheduler(config, rule, optimizer, sink)
        for sequence_id, gradient in enumerate(
            ([1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0])
        ):
            scheduler.record(MicroBatchResult(sequence_id, 1, gradient))
        self.assertEqual(scheduler.completed_updates, 1)
        self.assertEqual(scheduler.pending_microbatches, 1)

        with tempfile.TemporaryDirectory(prefix="step-reload-") as directory:
            path = Path(directory) / "state.json"
            save_training_checkpoint(path, scheduler)
            first_updates = None
            for _ in range(5):
                _, restored = load_training_checkpoint(path)
                if first_updates is None:
                    first_updates = restored.completed_updates
                self.assertEqual(restored.completed_updates, first_updates)
                self.assertEqual(restored.pending_microbatches, 1)
                self.assertEqual(restored.pending_samples, 1)
                self.assertEqual(
                    restored.optimizer.parameters, scheduler.optimizer.parameters
                )


if __name__ == "__main__":
    unittest.main()
