import math
import unittest

from shardclip.clipping import (
    ClipResult,
    clip_local_shard,
    dense_reference_clip,
    squared_norm,
)
from shardclip.metrics import (
    AcceptanceThresholds,
    communication_benefit,
    evaluate_acceptance,
    memory_benefit,
)


class ClippingTests(unittest.TestCase):
    def test_sharded_clip_matches_dense_reference(self) -> None:
        shards = [
            [0.5, -1.25, 2.0, 0.0],
            [3.5, -0.75, 0.25, 1.0],
            [-2.0, 0.125, 4.0, -0.5],
        ]
        reference, dense_norm, dense_scale = dense_reference_clip(shards, 3.0)
        local_squares = [squared_norm(shard) for shard in shards]
        global_squared = math.fsum(local_squares)

        outputs: list[list[float]] = []
        for shard, local_squared in zip(shards, local_squares):
            result = clip_local_shard(
                shard,
                3.0,
                lambda _value, total=global_squared: total,
            )
            self.assertIsInstance(result, ClipResult)
            self.assertEqual(result.local_squared_norm, local_squared)
            self.assertEqual(result.elements, len(shard))
            outputs.extend(shard)

        self.assertAlmostEqual(dense_norm, math.sqrt(global_squared), places=15)
        self.assertLessEqual(
            max(abs(actual - expected) for actual, expected in zip(outputs, reference)),
            1e-12,
        )
        self.assertAlmostEqual(
            math.sqrt(squared_norm(outputs)),
            3.0,
            places=12,
        )
        self.assertAlmostEqual(result.scale, dense_scale, places=15)
        self.assertTrue(result.clipped)

    def test_no_clip_keeps_values(self) -> None:
        shard = [0.1, 0.2, 0.3]
        result = clip_local_shard(shard, 100.0, lambda value: value)
        self.assertFalse(result.clipped)
        self.assertEqual(result.scale, 1.0)
        self.assertEqual(shard, [0.1, 0.2, 0.3])

    def test_non_inplace_leaves_input_unchanged(self) -> None:
        shard = [3.0, 4.0]
        result = clip_local_shard(
            shard, 2.5, lambda value: value, inplace=False
        )
        self.assertEqual(shard, [3.0, 4.0])
        self.assertAlmostEqual(result.scale, 0.5)

    def test_invalid_threshold_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            clip_local_shard([1.0], 0.0, lambda value: value)
        with self.assertRaises(ValueError):
            clip_local_shard([1.0], float("nan"), lambda value: value)


class MetricTests(unittest.TestCase):
    def test_communication_credit_is_voided_on_numeric_mismatch(self) -> None:
        benefit = communication_benefit(
            world_size=4,
            local_elements=65_536,
            bytes_per_parameter=8,
            protocol_bytes_per_worker=16,
            max_parameter_error=2e-6,
            tolerance=1e-6,
        )
        self.assertGreater(benefit.raw_reduction, 0.30)
        self.assertFalse(benefit.valid)
        self.assertEqual(benefit.credited_reduction, 0.0)

    def test_report_fails_when_communication_credit_is_void(self) -> None:
        report = evaluate_acceptance(
            world_size=4,
            local_elements=65_536,
            bytes_per_parameter=8,
            protocol_bytes_per_worker=16,
            protocol_extra_bytes=128,
            max_parameter_error=1.01e-6,
        )
        self.assertFalse(report.equivalence_valid)
        self.assertEqual(report.communication.credited_reduction, 0.0)
        self.assertFalse(report.passed)

    def test_all_gates_pass_with_exact_scalar_protocol(self) -> None:
        report = evaluate_acceptance(
            world_size=4,
            local_elements=65_536,
            bytes_per_parameter=8,
            protocol_bytes_per_worker=16,
            protocol_extra_bytes=512,
            max_parameter_error=0.0,
            thresholds=AcceptanceThresholds(),
        )
        self.assertTrue(report.passed)
        self.assertGreaterEqual(report.communication.credited_reduction, 0.30)
        self.assertLessEqual(report.memory.growth_ratio, 0.20)

    def test_memory_gate_rejects_large_workspace(self) -> None:
        benefit = memory_benefit(
            world_size=2,
            local_elements=4,
            bytes_per_parameter=8,
            protocol_extra_bytes=100,
            max_growth=0.20,
        )
        self.assertGreater(benefit.growth_ratio, 0.20)
        self.assertFalse(benefit.valid)


if __name__ == "__main__":
    unittest.main()
