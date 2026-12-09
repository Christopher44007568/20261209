"""Correctness tests for the Rust indexio backend against the Python reference."""

from __future__ import annotations

import array
import copy
import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import indexio
from indexio import reference


class GatherTests(unittest.TestCase):
    def test_basic_gather_i64(self):
        source = array.array("q", [10, 20, 30, 40])
        out = indexio.gather(source, array.array("q", [0, 3, 1]))
        self.assertEqual(out, array.array("q", [10, 40, 20]))

    def test_negative_indices(self):
        source = array.array("q", [10, 20, 30, 40])
        out = indexio.gather(source, array.array("q", [-1, -4, -2]))
        self.assertEqual(out, array.array("q", [40, 10, 30]))

    def test_gather_f64_matches_reference(self):
        source = array.array("d", [1.5, -2.25, 3.0, 4.75])
        indices = [3, -1, 0, 0, -4]
        out = indexio.gather(source, indices)
        self.assertEqual(list(out), reference.reference_gather(list(source), indices))

    def test_duplicate_indices_gather(self):
        source = array.array("q", [7, 8, 9])
        out = indexio.gather(source, [1, 1, 1])
        self.assertEqual(list(out), [8, 8, 8])

    def test_empty_batch_gather(self):
        source = array.array("q", [1, 2, 3])
        out = indexio.gather(source, array.array("q"))
        self.assertEqual(out.typecode, "q")
        self.assertEqual(len(out), 0)

    def test_gather_on_empty_source_only_accepts_empty_batch(self):
        source = array.array("q")
        self.assertEqual(list(indexio.gather(source, [])), [])
        with self.assertRaises(IndexError):
            indexio.gather(source, [0])
        with self.assertRaises(IndexError):
            indexio.gather(source, [-1])

    def test_out_of_bounds_rejects_whole_gather(self):
        source = array.array("q", [1, 2, 3])
        with self.assertRaises(IndexError):
            indexio.gather(source, [0, 3, 1])
        with self.assertRaises(IndexError):
            indexio.gather(source, [-4])


class ScatterTests(unittest.TestCase):
    def test_basic_scatter(self):
        target = array.array("q", [0, 0, 0, 0])
        indexio.scatter(target, [0, 2], [11, 22])
        self.assertEqual(list(target), [11, 0, 22, 0])

    def test_last_write_wins_is_stable(self):
        target = array.array("q", [0, 0, 0])
        indices = [1, 1, 0, 1, -2]
        values = [1, 2, 3, 4, 5]
        indexio.scatter(target, indices, values)
        expected = reference.reference_scatter([0, 0, 0], indices, values)
        self.assertEqual(list(target), expected)
        self.assertEqual(list(target), [3, 5, 0])

    def test_scatter_negative_indices_f64(self):
        target = array.array("d", [0.0, 0.0, 0.0])
        indexio.scatter(target, [-1, -3], [9.5, 1.25])
        self.assertEqual(list(target), [1.25, 0.0, 9.5])

    def test_oob_leaves_target_untouched(self):
        target = array.array("q", [7, 8, 9])
        snapshot = copy.deepcopy(target)
        with self.assertRaises(IndexError):
            indexio.scatter(target, [0, 99, 1], [1, 2, 3])
        self.assertEqual(target, snapshot)
        with self.assertRaises(IndexError):
            indexio.scatter(target, [-4], [1])
        self.assertEqual(target, snapshot)

    def test_empty_scatter_is_deterministic_noop(self):
        target = array.array("q", [4, 5, 6])
        before = copy.deepcopy(target)
        indexio.scatter(target, array.array("q"), array.array("q"))
        self.assertEqual(target, before)

    def test_length_mismatch(self):
        target = array.array("q", [0, 0])
        with self.assertRaises(ValueError):
            indexio.scatter(target, [0, 1], [1])

    def test_conflicting_values_resolve_to_one_final_value(self):
        # Same position written with different values: exactly one survives,
        # and it is always the last write in batch order.
        for _ in range(50):
            target = array.array("q", [0] * 8)
            indices = [random.randrange(8) for _ in range(40)]
            values = [random.randrange(1_000_000) for _ in range(40)]
            indexio.scatter(target, indices, values)
            expected = reference.reference_scatter([0] * 8, indices, values)
            self.assertEqual(list(target), expected)


class MergeTests(unittest.TestCase):
    def test_merge_duplicates_mapping(self):
        merged = indexio.merge_duplicates(
            5, array.array("q", [4, 0, 4, -1, 0]), array.array("q", [1, 2, 3, 4, 5])
        )
        self.assertEqual(merged, {4: 4, 0: 5})

    def test_merge_empty(self):
        self.assertEqual(indexio.merge_duplicates(3, [], array.array("q")), {})

    def test_merge_oob_rejects_batch(self):
        with self.assertRaises(IndexError):
            indexio.merge_duplicates(3, [0, 5], array.array("q", [1, 2]))


class ReferenceParityTests(unittest.TestCase):
    def test_randomized_parity_i64(self):
        rng = random.Random(20261209)
        for _ in range(200):
            length = rng.randrange(1, 64)
            batch = rng.randrange(0, 100)
            source = array.array("q", (rng.randrange(-10_000, 10_000) for _ in range(length)))
            indices = [rng.randrange(-length, length) for _ in range(batch)]
            self.assertEqual(
                list(indexio.gather(source, indices)),
                reference.reference_gather(list(source), indices),
            )
            target = array.array("q", (rng.randrange(-10_000, 10_000) for _ in range(length)))
            values = array.array("q", (rng.randrange(-10_000, 10_000) for _ in range(batch)))
            expected = reference.reference_scatter(list(target), indices, list(values))
            indexio.scatter(target, indices, values)
            self.assertEqual(list(target), expected)


if __name__ == "__main__":
    unittest.main(verbosity=2)
