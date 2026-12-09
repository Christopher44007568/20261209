"""Unit tests for the deterministic scale policies."""

from __future__ import annotations

import math
import unittest

from scale_control.controller import (
    ACTION_COMMIT,
    ACTION_SKIP_OVERFLOW,
    AdaptiveScaleController,
    ControllerConfig,
    FixedScaleController,
    build_controller,
)
from scale_control.dtypes import FP16_MIN_NORMAL


class TestAdaptiveController(unittest.TestCase):
    def test_power_of_two_scale_and_initial_state(self):
        controller = AdaptiveScaleController(ControllerConfig(init_exp=16))
        self.assertEqual(controller.scale, 2.0 ** 16)
        self.assertEqual(controller.exp, 16)

    def test_overflow_skips_and_halves_scale(self):
        controller = AdaptiveScaleController(ControllerConfig(init_exp=16))
        verdict = controller.observe(gmax=100.0, round_index=0)
        self.assertEqual(verdict.action, ACTION_SKIP_OVERFLOW)
        self.assertEqual(verdict.used_exp, 16)
        self.assertEqual(verdict.next_exp, 15)
        self.assertEqual(controller.exp, 15)
        self.assertEqual(controller.overflow_count, 1)
        self.assertEqual(controller.commit_count, 0)

    def test_non_finite_global_gradient_is_overflow(self):
        controller = AdaptiveScaleController()
        verdict = controller.observe(gmax=math.inf, finite=False)
        self.assertEqual(verdict.action, ACTION_SKIP_OVERFLOW)
        self.assertEqual(controller.exp, controller.config.init_exp - 1)

    def test_zero_gradient_commits_and_holds_scale(self):
        controller = AdaptiveScaleController(ControllerConfig(init_exp=15))
        verdict = controller.observe(gmax=0.0, round_index=0)
        self.assertEqual(verdict.action, ACTION_COMMIT)
        self.assertTrue(verdict.zero)
        self.assertEqual(verdict.used_exp, 15)
        self.assertEqual(verdict.next_exp, 15)
        self.assertEqual(controller.exp, 15)
        self.assertEqual(controller.commit_count, 1)

    def test_tiny_rounds_do_not_ratchet_scale_up(self):
        controller = AdaptiveScaleController(ControllerConfig(init_exp=16))
        # One borderline round at exp16 overflows and backs off to 15; then
        # normal rounds settle at the envelope ceiling exp=15.
        controller.observe(1.0, round_index=0)          # overflow at exp16
        normal = controller.observe(1.0, round_index=1)  # commit, envelope=1
        self.assertEqual(normal.action, ACTION_COMMIT)
        self.assertEqual(controller.exp, 15)
        for t in range(2, 20):
            verdict = controller.observe(1e-7 * (1 if t % 2 else 3), round_index=t)
            self.assertEqual(verdict.action, ACTION_COMMIT)
            self.assertTrue(verdict.tiny)
            self.assertEqual(controller.exp, 15)
            # The tiny update stays in the FP16 normal range at this scale.
            self.assertGreaterEqual(1e-7 * controller.scale, FP16_MIN_NORMAL)

    def test_recovery_after_spike_is_bounded(self):
        controller = AdaptiveScaleController(ControllerConfig(init_exp=15))
        # A huge spike forces several backoffs.
        for t in range(6):
            verdict = controller.observe(1e4, round_index=t)
            self.assertEqual(verdict.action, ACTION_SKIP_OVERFLOW)
        depressed_exp = controller.exp
        self.assertLess(depressed_exp, 10)
        # Clean normal rounds recover toward the envelope ceiling quickly.
        recovered_at = None
        for step in range(1, 12):
            verdict = controller.observe(1.0, round_index=100 + step)
            if controller.exp >= 14:
                recovered_at = step
                break
        self.assertIsNotNone(recovered_at, "scale never recovered after spike")
        self.assertLessEqual(recovered_at, 6)

    def test_scale_never_leaves_clamp_range(self):
        config = ControllerConfig(init_exp=0, min_exp=-5, max_exp=5)
        controller = AdaptiveScaleController(config)
        for _ in range(30):
            controller.observe(1e9)  # repeated overflow drives to floor
        self.assertEqual(controller.exp, -5)
        for _ in range(30):
            controller.observe(0.0)  # zero must not raise
        self.assertEqual(controller.exp, -5)

    def test_state_roundtrip_and_replay_equality(self):
        first = AdaptiveScaleController(ControllerConfig(init_exp=16))
        sequence = [0.0, 1e-7, 1.0, 12.0, 0.5, 1e4, 0.0, 3e-8, 1.1]
        verdicts_a = [first.observe(g) for g in sequence]

        restored = AdaptiveScaleController(ControllerConfig(init_exp=16))
        restored.load_state_dict(first.state_dict())
        self.assertEqual(restored.state_dict(), first.state_dict())

        fresh = AdaptiveScaleController(ControllerConfig(init_exp=16))
        verdicts_b = [fresh.observe(g) for g in sequence]
        self.assertEqual([v.to_dict() for v in verdicts_a],
                         [v.to_dict() for v in verdicts_b])

        # Restored controller continues identically to the original.
        extra = [0.7, 80.0, 0.0]
        continue_a = [first.observe(g) for g in extra]
        continue_b = [restored.observe(g) for g in extra]
        self.assertEqual([v.to_dict() for v in continue_a],
                         [v.to_dict() for v in continue_b])

    def test_clone_independent_and_equal(self):
        controller = AdaptiveScaleController()
        controller.observe(5.0)
        clone = controller.clone()
        self.assertEqual(clone.state_dict(), controller.state_dict())
        clone.observe(1e5)
        self.assertNotEqual(clone.exp, controller.exp)

    def test_factory(self):
        self.assertIsInstance(build_controller("adaptive"), AdaptiveScaleController)
        self.assertIsInstance(build_controller("fixed"), FixedScaleController)
        with self.assertRaises(ValueError):
            build_controller("unknown")


class TestFixedController(unittest.TestCase):
    def test_scale_never_changes(self):
        controller = FixedScaleController(ControllerConfig(init_exp=16))
        actions = []
        for gmax in [0.0, 1e-7, 0.5, 1.0, 12.0, 1e4]:
            verdict = controller.observe(gmax)
            actions.append(verdict.action)
            self.assertEqual(controller.exp, 16)
            self.assertEqual(verdict.used_exp, 16)
            self.assertEqual(verdict.next_exp, 16)
        self.assertIn(ACTION_SKIP_OVERFLOW, actions)
        self.assertIn(ACTION_COMMIT, actions)
        self.assertEqual(controller.overflow_count, actions.count(ACTION_SKIP_OVERFLOW))


if __name__ == "__main__":
    unittest.main()
