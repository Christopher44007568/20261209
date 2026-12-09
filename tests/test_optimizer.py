"""Optimizer update and snapshot round-trip tests."""

from __future__ import annotations

import math
import unittest

from scale_control.optimizer import SGD


class TestSGD(unittest.TestCase):
    def test_plain_sgd_update(self):
        optimizer = SGD([0.0, 0.0], lr=0.1, momentum=0.0)
        optimizer.step([1.0, -2.0])
        self.assertAlmostEqual(optimizer.params[0], -0.1)
        self.assertAlmostEqual(optimizer.params[1], 0.2)
        self.assertEqual(optimizer.step_count, 1)

    def test_momentum_state_and_zero_gradient(self):
        optimizer = SGD([0.0], lr=0.1, momentum=0.9)
        optimizer.step([1.0])
        # v = 0.9*0 + 1 = 1; p -= 0.1*1
        self.assertAlmostEqual(optimizer.velocity[0], 1.0)
        self.assertAlmostEqual(optimizer.params[0], -0.1)
        optimizer.step([0.0])
        # v = 0.9*1 + 0 = 0.9; p -= 0.09
        self.assertAlmostEqual(optimizer.velocity[0], 0.9)
        self.assertAlmostEqual(optimizer.params[0], -0.19)

    def test_snapshot_roundtrip_continues_identically(self):
        optimizer = SGD([0.5, -0.25, 1.0], lr=0.03, momentum=0.8)
        gradients = [[0.1, -0.2, 0.3], [0.4, 0.0, -0.1], [-0.2, 0.2, 0.05]]
        for gradient in gradients:
            optimizer.step(gradient)
        state = optimizer.state_dict()

        restored = SGD([0.0], lr=0.0)
        restored.load_state_dict(state)
        self.assertEqual(restored.state_dict(), state)

        next_gradient = [0.07, -0.03, 0.11]
        expected = SGD(state["params"], lr=0.03, momentum=0.8)
        expected.load_state_dict(state)
        expected.step(next_gradient)
        optimizer.step(next_gradient)
        restored.step(next_gradient)
        self.assertEqual(restored.params, optimizer.params)
        self.assertEqual(restored.velocity, optimizer.velocity)
        self.assertEqual(expected.params, optimizer.params)

    def test_length_mismatch_rejected(self):
        optimizer = SGD([0.0, 0.0])
        with self.assertRaises(ValueError):
            optimizer.step([1.0])

    def test_finite_after_many_steps(self):
        optimizer = SGD([0.0] * 8, lr=1e-3, momentum=0.9)
        for t in range(500):
            optimizer.step([math.sin(t + i) for i in range(8)])
        self.assertTrue(all(math.isfinite(p) for p in optimizer.params))


if __name__ == "__main__":
    unittest.main()
