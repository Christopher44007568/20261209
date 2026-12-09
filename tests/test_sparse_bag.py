from __future__ import annotations

import math
import random
import unittest
from array import array

from sparse_embedding_bag import (
    BagShard,
    DenseEmbeddingBagReference,
    SparseEmbeddingBagLayer,
    seed_layer_from_reference,
)


def close_arrays(testcase: unittest.TestCase, actual, expected, rtol: float = 1e-10, atol: float = 1e-12) -> None:
    actual_values = list(actual)
    expected_values = list(expected)
    testcase.assertEqual(len(actual_values), len(expected_values))
    worst = 0.0
    for index, (actual_value, expected_value) in enumerate(zip(actual_values, expected_values)):
        scale = max(1.0, abs(float(expected_value)), abs(float(actual_value)))
        error = abs(float(actual_value) - float(expected_value)) / scale
        worst = max(worst, error)
        testcase.assertLessEqual(
            error,
            rtol,
            f"index {index}: actual={actual_value!r} expected={expected_value!r}",
        )
    testcase.assertLessEqual(abs(max((abs(float(x)) for x in actual_values), default=0.0) - max((abs(float(x)) for x in expected_values), default=0.0)), atol + rtol)


def gradient_rows(result, ids, dim):
    return {feature_id: result.gradient_for_id(feature_id) for feature_id in ids}


class CorrectnessTests(unittest.TestCase):
    def test_duplicates_empty_bags_missing_and_mean_match_dense(self) -> None:
        dim = 6
        vocab_size = 24
        ids = [
            3, 3, 7, -1, None,
            3, 0, 7, 9, -1,
            12, 3, 7,
        ]
        offsets = [0, 0, 5, 5, 10, 13]
        rng = random.Random(2024)
        grad_output = [
            [rng.uniform(-1.0, 1.0) for _ in range(dim)]
            for _ in range(len(offsets) - 1)
        ]

        reference = DenseEmbeddingBagReference(
            vocab_size, dim, dtype="d", seed=2024, initial_scale=0.15
        )
        layer = SparseEmbeddingBagLayer(dim, dtype="d", backend="inline")
        seed_layer_from_reference(layer, reference, ids)

        result = layer.train_batch(
            ids,
            offsets,
            grad_output,
            lr=0.03,
            mode="mean",
            num_shards=3,
            return_gradients=True,
        )
        reference_outputs = reference.train_batch(
            ids, offsets, grad_output, lr=0.03, mode="mean"
        )

        close_arrays(self, result.outputs, reference_outputs, rtol=1e-12, atol=1e-12)

        expected_counts = {0: 1, 3: 4, 7: 3, 9: 1, 12: 1}
        self.assertEqual(layer.table.size, len(expected_counts))
        for feature_id, expected_count in expected_counts.items():
            self.assertEqual(result.count_for_id(feature_id), expected_count, feature_id)
            self.assertEqual(reference.counts[feature_id], expected_count, feature_id)
            close_arrays(
                self,
                result.gradient_for_id(feature_id),
                reference.gradient_row(feature_id),
                rtol=1e-12,
                atol=1e-12,
            )
            close_arrays(
                self,
                result.parameter_for_id(feature_id),
                reference.parameter_row(feature_id),
                rtol=1e-12,
                atol=1e-12,
            )

        for absent_id in (1, 2, 4, 5, 6, 8, 10, 11, 13, 23):
            self.assertEqual(layer.table.row_for(absent_id), -1)
            self.assertEqual(result.count_for_id(absent_id), 0)

        self.assertEqual(list(result.outputs[:dim]), [0.0] * dim)
        self.assertEqual(list(result.outputs[2 * dim : 3 * dim]), [0.0] * dim)

    def test_weighted_sum_duplicates_match_dense(self) -> None:
        dim = 4
        ids = [1, 1, 2, -1]
        offsets = [0, 2, 4]
        weights = [0.5, 0.25, 2.0, 9.0]
        grad_output = [
            [1.0, 0.0, -1.0, 0.5],
            [0.25, 0.75, -0.5, 1.0],
        ]

        reference = DenseEmbeddingBagReference(8, dim, dtype="d", seed=9)
        layer = SparseEmbeddingBagLayer(dim, dtype="d", backend="inline")
        seed_layer_from_reference(layer, reference, ids)

        result = layer.train_batch(
            ids, offsets, grad_output, lr=0.02, weights=weights, mode="sum"
        )
        reference_outputs = reference.train_batch(
            ids, offsets, grad_output, lr=0.02, weights=weights, mode="sum"
        )

        close_arrays(self, result.outputs, reference_outputs, rtol=1e-12)
        self.assertEqual(result.count_for_id(1), 2)
        self.assertEqual(result.count_for_id(2), 1)
        for feature_id in (1, 2):
            close_arrays(
                self,
                result.gradient_for_id(feature_id),
                reference.gradient_row(feature_id),
                rtol=1e-12,
            )
            close_arrays(
                self,
                result.parameter_for_id(feature_id),
                reference.parameter_row(feature_id),
                rtol=1e-12,
            )

    def test_forced_hash_collision_does_not_lose_or_swap_records(self) -> None:
        dim = 3
        ids = [101, 101, 202, 303, 202]
        offsets = [0, 2, 4, 5]
        grad_output = [
            [1.0, 0.0, 0.0],
            [0.0, 2.0, 0.0],
            [0.0, 0.0, 3.0],
        ]

        reference = DenseEmbeddingBagReference(1000, dim, dtype="d", seed=31)
        layer = SparseEmbeddingBagLayer(
            dim,
            dtype="d",
            backend="inline",
            slot_hasher=lambda feature_id, capacity: 0,
        )
        seed_layer_from_reference(layer, reference, ids)
        self.assertGreater(layer.table.probe_steps, 0)

        result = layer.train_batch(
            ids, offsets, grad_output, lr=0.0, mode="sum", num_shards=2
        )
        reference.train_batch(ids, offsets, grad_output, lr=0.0, mode="sum")

        self.assertEqual(result.gradient_for_id(101), [2.0, 0.0, 0.0])
        self.assertEqual(result.gradient_for_id(202), [0.0, 2.0, 3.0])
        self.assertEqual(result.gradient_for_id(303), [0.0, 2.0, 0.0])
        self.assertEqual(
            {result.count_for_id(i) for i in (101, 202, 303)},
            {2, 2, 1},
        )
        for feature_id in (101, 202, 303):
            self.assertEqual(
                result.gradient_for_id(feature_id),
                reference.gradient_row(feature_id),
            )

    def test_all_missing_and_empty_batch_creates_no_update(self) -> None:
        dim = 4
        ids = [-1, None, -1]
        offsets = [0, 0, 3]
        grad_output = [[0.0] * dim, [1.0, 2.0, 3.0, 4.0]]
        layer = SparseEmbeddingBagLayer(dim, dtype="f")
        result = layer.train_batch(ids, offsets, grad_output, lr=0.1, mode="sum")
        self.assertEqual(layer.table.size, 0)
        self.assertEqual(len(layer.table.params), 0)
        self.assertEqual(len(layer.table.row_ids), 0)
        self.assertEqual(len(layer.table.counts), 0)
        self.assertEqual(list(result.outputs), [0.0] * (2 * dim))
        self.assertEqual(len(result.gradients), 0)

        with self.assertRaises(ValueError):
            layer.train_shards([])
        with self.assertRaises(ValueError):
            layer.train_batch([1], [0, 2], [0.0] * dim)

    def test_float32_parameter_error_within_required_tolerance(self) -> None:
        dim = 8
        ids = [4, 4, 9, 2, 4, 9, 15, -1, 2]
        offsets = [0, 3, 6, 9]
        rng = random.Random(77)
        grad_output = [[rng.uniform(-2, 2) for _ in range(dim)] for _ in range(3)]

        reference = DenseEmbeddingBagReference(32, dim, dtype="f", seed=77, initial_scale=0.2)
        layer = SparseEmbeddingBagLayer(dim, dtype="f", backend="inline")
        seed_layer_from_reference(layer, reference, ids)
        result = layer.train_batch(
            ids, offsets, grad_output, lr=0.01, mode="mean", num_shards=2
        )
        reference.train_batch(ids, offsets, grad_output, lr=0.01, mode="mean")

        worst_relative = 0.0
        for feature_id in sorted(set(int(x) for x in ids if x is not None and int(x) != -1)):
            sparse_param = result.parameter_for_id(feature_id)
            dense_param = reference.parameter_row(feature_id)
            for sparse_value, dense_value in zip(sparse_param, dense_param):
                worst_relative = max(
                    worst_relative,
                    abs(sparse_value - dense_value) / max(1e-12, abs(dense_value)),
                )
        self.assertLess(worst_relative, 1e-6, f"worst relative error {worst_relative}")

    def test_multiple_steps_accumulate_counts_and_parameters(self) -> None:
        dim = 8
        vocab_size = 64
        rng = random.Random(99)
        reference = DenseEmbeddingBagReference(
            vocab_size, dim, dtype="d", seed=99, initial_scale=0.1
        )
        layer = SparseEmbeddingBagLayer(dim, dtype="d", backend="inline")

        batches = []
        all_ids = []
        for _step in range(3):
            bag_count = 24
            ids = []
            offsets = [0]
            for bag in range(bag_count):
                length = 0 if bag % 7 == 0 else rng.randint(1, 8)
                for _position in range(length):
                    feature_id = rng.randrange(vocab_size)
                    if rng.random() < 0.08:
                        feature_id = -1
                    ids.append(feature_id)
                offsets.append(len(ids))
            grad_output = [
                [rng.uniform(-1.0, 1.0) for _ in range(dim)]
                for _ in range(bag_count)
            ]
            batches.append((ids, offsets, grad_output))
            all_ids.extend(ids)

        seed_layer_from_reference(layer, reference, all_ids)

        for step, (ids, offsets, grad_output) in enumerate(batches):
            result = layer.train_batch(
                ids,
                offsets,
                grad_output,
                lr=0.01,
                mode="mean",
                num_shards=4,
                return_gradients=True,
            )
            reference_outputs = reference.train_batch(
                ids, offsets, grad_output, lr=0.01, mode="mean"
            )
            close_arrays(self, result.outputs, reference_outputs, rtol=1e-11, atol=1e-12)

            for feature_id in range(vocab_size):
                self.assertEqual(
                    result.count_for_id(feature_id),
                    int(reference.counts[feature_id]),
                    f"step {step} count for {feature_id}",
                )
                if layer.table.row_for(feature_id) >= 0:
                    close_arrays(
                        self,
                        result.parameter_for_id(feature_id),
                        reference.parameter_row(feature_id),
                        rtol=1e-11,
                        atol=1e-12,
                    )

            for feature_id in sorted({value for value in ids if value != -1}):
                close_arrays(
                    self,
                    result.gradient_for_id(feature_id),
                    reference.gradient_row(feature_id),
                    rtol=1e-11,
                    atol=1e-12,
                )


class ShardOrderAndWorkerTests(unittest.TestCase):
    DIM = 4

    def build_shards(self) -> list[BagShard]:
        dim = self.DIM
        gradient = lambda bag: [
            0.37 * (bag + 1) + 0.11 * dimension
            for dimension in range(dim)
        ]
        return [
            BagShard(
                [7],
                [0, 1],
                [gradient(0)],
                dim,
                bag_indices=[0],
                name="tiny",
            ),
            BagShard(
                [1, 1, 1, 1, 1, 2, 2],
                [0, 5, 7],
                [gradient(1), gradient(2)],
                dim,
                bag_indices=[1, 2],
                name="hot-skew",
            ),
            BagShard(
                [],
                [0, 0],
                [gradient(3)],
                dim,
                bag_indices=[3],
                name="empty-bag",
            ),
            BagShard(
                [3, 4, -1, 3, 5],
                [0, 5],
                [gradient(4)],
                dim,
                bag_indices=[4],
                name="missing",
            ),
            BagShard(
                [9 if position % 3 else 10 if position % 3 == 1 else 11 for position in range(80)],
                [0, 40, 80],
                [gradient(5), gradient(6)],
                dim,
                bag_indices=[5, 6],
                name="large-skew",
            ),
        ]

    def run_configuration(self, shards, order, backend, workers):
        layer = SparseEmbeddingBagLayer(
            self.DIM, dtype="d", backend=backend, num_workers=workers
        )
        observed = sorted(
            {
                int(feature_id)
                for shard in shards
                for feature_id in shard.data.ids
                if int(feature_id) != -1
            }
        )
        for feature_id in observed:
            row, _ = layer.table.insert(feature_id)
            layer.table.set_row_values(
                row,
                [(feature_id + 1) * 0.01 + dimension * 0.0007 for dimension in range(self.DIM)],
            )
        result = layer.train_shards(
            [shards[index] for index in order], lr=0.02, return_gradients=True
        )
        return (
            list(result.outputs),
            list(result.gradients),
            list(result.table.params),
            [int(value) for value in result.counts],
        )

    def test_shard_reorder_and_worker_backends_are_identical(self) -> None:
        shards = self.build_shards()
        orders = {
            "original": [0, 1, 2, 3, 4],
            "reversed": [4, 3, 2, 1, 0],
            "permuted": [2, 4, 0, 3, 1],
        }
        baseline = self.run_configuration(shards, orders["original"], "inline", 1)

        configurations = [
            ("original", "inline", 1),
            ("reversed", "inline", 1),
            ("permuted", "inline", 1),
            ("reversed", "thread", 4),
            ("permuted", "thread", 4),
            ("original", "thread", 2),
            ("reversed", "process", 2),
            ("permuted", "process", 2),
            ("original", "process", 3),
        ]
        for order_name, backend, workers in configurations:
            with self.subTest(order=order_name, backend=backend, workers=workers):
                actual = self.run_configuration(
                    shards, orders[order_name], backend, workers
                )
                for component, baseline_component in zip(actual, baseline):
                    self.assertEqual(len(component), len(baseline_component))
                    for actual_value, expected_value in zip(component, baseline_component):
                        if isinstance(expected_value, int):
                            self.assertEqual(actual_value, expected_value)
                        else:
                            self.assertAlmostEqual(
                                actual_value, expected_value, delta=1e-12
                            )


class MemoryAccountingTests(unittest.TestCase):
    def test_compact_table_overhead_under_1_4_for_16_dim_float32(self) -> None:
        layer = SparseEmbeddingBagLayer(dim=16, dtype="f", initial_capacity=64)
        unique_count = 12_000
        for feature_id in range(unique_count):
            layer.table.insert(1_000_000 + feature_id)
        report = layer.memory_report()
        self.assertEqual(report["unique_ids"], unique_count)
        self.assertLessEqual(report["overhead_ratio"], 1.4, report)

    def test_hash_distribution_uses_all_reasonable_slots(self) -> None:
        layer = SparseEmbeddingBagLayer(dim=4, dtype="d", initial_capacity=16)
        for feature_id in range(10_000):
            layer.table.insert(feature_id)
        occupied = sum(1 for row in layer.table.slot_rows if int(row) != -1)
        self.assertGreater(occupied / layer.table.capacity, 0.65)
        layer.table.probe_steps = 0
        for feature_id in range(10_000):
            self.assertEqual(layer.table.row_for(feature_id), feature_id)
        self.assertLess(layer.table.probe_steps / layer.table.size, 3.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
