import os
import tempfile
import unittest

from actrecompute.checkpoint import (
    load_checkpoint,
    load_intermediate_bundle,
    save_checkpoint,
    save_intermediate_bundle,
)
from actrecompute.config import TrainConfig
from actrecompute.data import batch_for_step
from actrecompute.errors import CancellationRequested, CheckpointIntegrityError
from actrecompute.memory import MemoryLedger
from actrecompute.model import DeterministicMLP
from actrecompute.planning import UNIFORM, uniform_plan
from actrecompute.tensorops import allclose

try:
    from .common import assert_parameters_equal, make_trainer, small_model
except ImportError:  # pragma: no cover - discovery import path
    from common import assert_parameters_equal, make_trainer, small_model


class ResumeAndCancellationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = os.path.join(self.temp.name, "checkpoint.json")

    def test_checkpoint_resume_reproduces_full_trajectory(self):
        config = small_model(layers=10, width=8, batch_size=12, seed=505)
        config_train = TrainConfig(
            model=config, mode="selective", save_budget=2, learning_rate=1.0e-3
        )
        reference = make_trainer("selective", model=config, save_budget=2)
        reference.run(6)

        interrupted = make_trainer("selective", model=config, save_budget=2)
        interrupted.run(3)
        save_checkpoint(interrupted, self.path, extra={"epoch": 1})

        restored = make_trainer("selective", model=config, save_budget=2)
        restored, extra = load_checkpoint(self.path, restored)
        self.assertEqual(restored.step, 3)
        self.assertEqual(extra, {"epoch": 1})
        restored.run(3)

        assert_parameters_equal(reference, restored)
        self.assertEqual(
            reference.optimizer.state_dict(), restored.optimizer.state_dict()
        )
        reference_losses = [item["loss"] for item in reference.history]
        restored_losses = [item["loss"] for item in restored.history]
        self.assertEqual(reference_losses, restored_losses)

    def test_checkpoint_checksum_rejects_tampering(self):
        trainer = make_trainer()
        trainer.train_step()
        save_checkpoint(trainer, self.path)
        with open(self.path, encoding="utf-8") as handle:
            raw = handle.read()
        tampered = raw.replace('"step": 1', '"step": 2', 1)
        self.assertNotEqual(raw, tampered)
        with open(self.path, "w", encoding="utf-8") as handle:
            handle.write(tampered)
        with self.assertRaises(CheckpointIntegrityError):
            load_checkpoint(self.path)

    def test_cancellation_after_one_segment_counts_real_work(self):
        config = small_model(layers=12, width=8, batch_size=16, seed=606)
        trainer = make_trainer(UNIFORM, model=config, window=3)

        def cancel_after_one_completed_segment():
            counters = trainer.active_counters
            return (
                counters is not None
                and counters.segment_replays_completed >= 1
            )

        with self.assertRaises(CancellationRequested) as context:
            trainer.train_step(cancel=cancel_after_one_completed_segment)
        counters = context.exception.counters
        self.assertTrue(counters.canceled)
        self.assertEqual(counters.planned_segments, 4)
        self.assertEqual(counters.planned_layer_replays, 12)
        self.assertEqual(counters.segment_replays_started, 1)
        self.assertEqual(counters.segment_replays_completed, 1)
        self.assertEqual(counters.layer_replays_completed, 3)
        self.assertEqual(counters.cancellation_requests, 1)
        self.assertEqual(trainer.totals["cancellation_requests"], 1)

    def test_immediate_cancellation_has_zero_executed_replays(self):
        config = small_model(layers=12, width=8, batch_size=16, seed=607)
        trainer = make_trainer(UNIFORM, model=config, window=3)
        with self.assertRaises(CancellationRequested) as context:
            trainer.train_step(cancel=lambda: True)
        counters = context.exception.counters
        self.assertTrue(counters.canceled)
        self.assertEqual(counters.segment_replays_started, 0)
        self.assertEqual(counters.segment_replays_completed, 0)
        self.assertEqual(counters.layer_replays_completed, 0)

    def test_changing_window_recounts_each_step(self):
        config = small_model(layers=12, width=8, batch_size=16, seed=608)
        trainer = make_trainer("selective", model=config, save_budget=2)
        for window in (2, 3, 4):
            result = trainer.train_step(mode=UNIFORM, window=window)
            self.assertEqual(result.counters["window_size"], window)
            self.assertEqual(result.counters["layer_replays_completed"], 12)
            self.assertEqual(
                result.counters["segment_replays_completed"],
                len(result.plan["segments"]),
            )
        self.assertEqual(trainer.totals["layer_replays_completed"], 36)

    def test_intermediate_boundary_bundle_round_trip_and_integrity(self):
        config = small_model(layers=6, width=4, batch_size=3, seed=707)
        model = DeterministicMLP(config)
        x, _ = batch_for_step(config, 0)
        ledger = MemoryLedger(config.dtype_bytes)
        ledger.begin_step()
        cache0, hidden1 = model.forward_layer(0, x, ledger)
        cache1, hidden2 = model.forward_layer(1, hidden1, ledger)
        plan = uniform_plan(config.layers, 2).as_dict()
        bundle_path = os.path.join(self.temp.name, "intermediate.json")
        save_intermediate_bundle(
            bundle_path,
            step=0,
            plan=plan,
            boundaries={0: x, 2: hidden2},
            pending_gradient=hidden2,
            pending_segment=1,
            loss=0.125,
        )
        loaded = load_intermediate_bundle(bundle_path)
        self.assertEqual(loaded["pending_segment"], 1)
        self.assertEqual(loaded["loss"], 0.125)
        self.assertTrue(allclose(loaded["boundaries"][2], hidden2, rtol=0.0, atol=0.0))

        with open(bundle_path, encoding="utf-8") as handle:
            raw = handle.read()
        tampered = raw.replace('"pending_segment": 1', '"pending_segment": 2', 1)
        self.assertNotEqual(raw, tampered)
        with open(bundle_path, "w", encoding="utf-8") as handle:
            handle.write(tampered)
        with self.assertRaises(CheckpointIntegrityError):
            load_intermediate_bundle(bundle_path)


if __name__ == "__main__":
    unittest.main()
