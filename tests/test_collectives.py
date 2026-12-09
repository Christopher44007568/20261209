"""Tests for the deterministic mesh, dropout protocol and pollution guard."""

from __future__ import annotations

import math
import unittest

from scale_control.collectives import DeterministicMesh
from scale_control.controller import AdaptiveScaleController, ControllerConfig


class TestDeterministicMesh(unittest.TestCase):
    def test_barrier_ok_for_all_topologies(self):
        for world_size in (2, 4, 8):
            mesh = DeterministicMesh(world_size)
            membership = mesh.barrier(0)
            self.assertTrue(membership.ok)
            self.assertEqual(membership.live_ranks, tuple(range(world_size)))
            self.assertEqual(membership.missing_ranks, ())
            self.assertEqual(membership.barrier_count, 1)

    def test_scheduled_dropout_aborts_barrier(self):
        mesh = DeterministicMesh(4, drop_rounds={7})
        membership = mesh.barrier(7)
        self.assertFalse(membership.ok)
        self.assertEqual(len(membership.missing_ranks), 1)
        self.assertEqual(len(membership.live_ranks), 3)
        # Other rounds still reach consensus.
        self.assertTrue(mesh.barrier(8).ok)

    def test_persistent_kill(self):
        mesh = DeterministicMesh(8)
        mesh.kill(3)
        membership = mesh.barrier(0)
        self.assertFalse(membership.ok)
        self.assertIn(3, membership.missing_ranks)
        mesh.revive(3)
        self.assertTrue(mesh.barrier(1).ok)

    def test_sharded_reduction_reconstructs_canonical_vector(self):
        canonical = [math.sin(i * 0.7) * 1000.0 + i * 0.25 for i in range(64)]
        for world_size in (2, 4, 8):
            mesh = DeterministicMesh(world_size)
            block = (64 + world_size - 1) // world_size
            payloads = []
            for rank in range(world_size):
                payload = [0.0] * 64
                start = rank * block
                end = min(64, start + block)
                if start < 64:
                    payload[start:end] = canonical[start:end]
                payloads.append(payload)
            reduced = mesh.allreduce_sum_vector(payloads)
            self.assertEqual(reduced, canonical)

    def test_reduction_is_order_independent(self):
        mesh = DeterministicMesh(4)
        vectors = [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]]
        first = mesh.allreduce_sum_vector(vectors)
        reversed_vectors = list(reversed(vectors))
        second = mesh.allreduce_sum_vector(reversed_vectors)
        self.assertEqual(first, second)
        self.assertEqual(first, [16.0, 20.0])

    def test_max_and_any_collectives(self):
        mesh = DeterministicMesh(4)
        self.assertEqual(mesh.allreduce_max_scalar([0.1, 5.0, 2.0, -1.0]), 5.0)
        self.assertTrue(mesh.allreduce_any([False, False, True, False]))
        mesh2 = DeterministicMesh(2)
        self.assertFalse(mesh2.allreduce_any([False, False]))

    def test_single_node_local_overflow_cannot_pollute_global_decision(self):
        """A rank whose LOCAL scaled shard overflows must not skip the round
        when the all-reduced global gradient cancels to a finite small value.
        Decisions are derived solely from the reduced statistic."""
        world_size = 4
        mesh = DeterministicMesh(world_size)
        # Data-parallel style full vectors: rank 0 carries a huge + spike at
        # coordinate 0, rank 1 carries the cancelling - spike; the remaining
        # ranks contribute zero.
        spike = 1e5
        rank_vectors = [
            [spike, 0.1],
            [-spike, 0.1],
            [0.0, 0.1],
            [0.0, 0.1],
        ]
        global_gradient = mesh.allreduce_sum_vector(rank_vectors)
        self.assertAlmostEqual(global_gradient[0], 0.0, places=10)
        self.assertAlmostEqual(global_gradient[1], 0.4, places=10)

        gmax = max(abs(x) for x in global_gradient)
        controller = AdaptiveScaleController(ControllerConfig(init_exp=14))
        verdict = controller.observe(gmax)
        self.assertEqual(verdict.action, "commit")
        self.assertEqual(verdict.used_exp, 14)

        # Contrast: if the unreduced local spike were used instead, the same
        # controller would skip -- proving the global reduction is the only
        # decision input and local state cannot drive the policy.
        local_verdict = controller.__class__(ControllerConfig(init_exp=14)).observe(spike)
        self.assertEqual(local_verdict.action, "skip_overflow")

    def test_rank_payload_length_mismatch_rejected(self):
        mesh = DeterministicMesh(2)
        with self.assertRaises(ValueError):
            mesh.allreduce_sum_vector([[1.0], [1.0, 2.0]])
        with self.assertRaises(ValueError):
            mesh.allreduce_sum_vector([[1.0]])  # one vector for two ranks


if __name__ == "__main__":
    unittest.main()
