import unittest

from actrecompute.memory import MemoryLedger, tensor_nbytes
from actrecompute.planning import (
    all_save_plan,
    selective_plan,
    uniform_plan,
)


class PlanningTests(unittest.TestCase):
    def test_all_save_boundaries_are_every_layer(self):
        plan = all_save_plan(5)
        self.assertEqual(plan.boundaries, (0, 1, 2, 3, 4, 5))
        self.assertFalse(plan.replay_enabled)
        self.assertEqual(plan.planned_layer_replays, 0)

    def test_uniform_partition_covers_all_layers(self):
        for layers, window in [(12, 4), (13, 4), (2, 8), (1, 1)]:
            plan = uniform_plan(layers, window)
            self.assertEqual(plan.boundaries[0], 0)
            self.assertEqual(plan.boundaries[-1], layers)
            self.assertEqual(
                sum(end - start for start, end in plan.segments), layers
            )
            self.assertTrue(
                all(end - start <= window for start, end in plan.segments)
            )
            self.assertEqual(plan.planned_layer_replays, layers)

    def test_selective_budget_is_balanced_for_unit_costs(self):
        plan = selective_plan(16, 4)
        self.assertEqual(len(plan.boundaries), 6)
        self.assertEqual(plan.boundaries[0], 0)
        self.assertEqual(plan.boundaries[-1], 16)
        self.assertEqual(plan.window, 4)
        self.assertEqual(plan.planned_layer_replays, 16)

    def test_selective_respects_expensive_layer_costs(self):
        costs = [1.0] * 16
        for index in range(5, 9):
            costs[index] = 100.0
        plan = selective_plan(16, 3, costs=costs)
        segment_costs = [
            sum(costs[start:end]) for start, end in plan.segments
        ]
        self.assertLessEqual(max(segment_costs), 107.0)
        self.assertTrue(any(5 < boundary < 9 for boundary in plan.boundaries))

    def test_invalid_plan_arguments(self):
        with self.assertRaises(ValueError):
            uniform_plan(0, 2)
        with self.assertRaises(ValueError):
            uniform_plan(8, 0)
        with self.assertRaises(ValueError):
            selective_plan(8, -1)
        with self.assertRaises(ValueError):
            selective_plan(8, 2, costs=[1.0] * 7)


class MemoryLedgerTests(unittest.TestCase):
    def test_allocation_balance_and_peak(self):
        ledger = MemoryLedger(dtype_bytes=4)
        ledger.add_fixed_bytes(100)
        ledger.begin_step()
        first = ledger.allocate(2, 3, role="a")
        second = ledger.allocate(4, 1, role="b")
        self.assertEqual(ledger.dynamic_live, 40)
        self.assertEqual(ledger.snapshot().peak_total_bytes, 140)
        first.release()
        second.release()
        snapshot = ledger.end_step()
        self.assertEqual(snapshot.live_dynamic_bytes, 0)
        self.assertEqual(snapshot.peak_dynamic_bytes, 40)
        self.assertEqual(snapshot.peak_total_bytes, 140)

    def test_leak_is_rejected_at_step_end(self):
        ledger = MemoryLedger()
        ledger.begin_step()
        ledger.allocate(3, 2)
        with self.assertRaises(RuntimeError):
            ledger.end_step()

    def test_tensor_nbytes(self):
        self.assertEqual(tensor_nbytes((2, 3), 4), 24)
        self.assertEqual(tensor_nbytes((4,), 8), 32)


if __name__ == "__main__":
    unittest.main()
