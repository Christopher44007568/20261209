"""Correctness and contract tests for the qdot package."""

from __future__ import annotations

import array
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from qdot import (  # noqa: E402
    DEFAULT_CHUNK,
    DEFAULT_WORKERS,
    SplitMix64,
    batch_dot,
    python_quantized_batch,
    quantize_vector_f64,
    reference_batch,
    scratch_bytes,
)


def sample(n: int, dim: int, seed: int = 7) -> tuple[array.array, array.array]:
    rng = SplitMix64(seed)
    total = n * dim
    a = array.array("f", (rng.next_float() for _ in range(total)))
    b = array.array("f", (rng.next_float() for _ in range(total)))
    return a, b


class CorrectnessTests(unittest.TestCase):
    def test_matches_reference_within_budget_across_dims(self) -> None:
        for dim in (1, 7, 16, 64, 128, 256, 512):
            with self.subTest(dim=dim):
                n = 128
                a, b = sample(n, dim)
                got = batch_dot(a, b, n, dim, chunk=33)
                reference = reference_batch(a, b, n, dim)
                for row in range(n):
                    denom = max(abs(float(reference[row])), 1e-3)
                    rel = abs(float(got[row]) - float(reference[row])) / denom
                    self.assertLessEqual(rel, 0.01, f"dim={dim} row={row}")

    def test_rust_path_matches_python_quantization_baseline(self) -> None:
        n, dim = 64, 50
        a, b = sample(n, dim)
        rust_out = batch_dot(a, b, n, dim)
        py_out = python_quantized_batch(a, b, n, dim)
        for row in range(n):
            self.assertAlmostEqual(float(rust_out[row]), float(py_out[row]), places=4)

    def test_accepts_plain_python_sequences(self) -> None:
        a = [0.1, -0.2, 0.3, 0.4]
        b = [0.5, 0.6, -0.7, 0.8]
        out = batch_dot(a, b, 1, 4)
        reference = sum(x * y for x, y in zip(a, b))
        self.assertAlmostEqual(out[0], reference, delta=abs(reference) * 0.01 + 1e-6)


class EdgeCaseTests(unittest.TestCase):
    def test_zero_vectors(self) -> None:
        a = array.array("f", [0.0] * 32)
        b, _ = sample(2, 16)
        out = batch_dot(a, b, 2, 16)
        self.assertTrue(all(x == 0.0 for x in out))

    def test_dim_one_and_unaligned_chunks(self) -> None:
        for n in (1, 31, 33, 100):
            a, b = sample(n, 1)
            out = batch_dot(a, b, n, 1, chunk=7)
            reference = reference_batch(a, b, n, 1)
            for row in range(n):
                self.assertAlmostEqual(out[row], reference[row], places=4)

    def test_empty_batch(self) -> None:
        out = batch_dot(array.array("f"), array.array("f"), 0, 8)
        self.assertEqual(len(out), 0)

    def test_invalid_arguments_raise(self) -> None:
        a, b = sample(2, 4)
        with self.assertRaises(ValueError):
            batch_dot(a, b, 2, 0)
        with self.assertRaises(ValueError):
            batch_dot(a, b, 3, 4)
        with self.assertRaises(ValueError):
            batch_dot(a, b, 2, 4, chunk=0)

    def test_wrong_typecode_rejected(self) -> None:
        doubles = array.array("d", [0.1] * 8)
        a, _ = sample(2, 4)
        with self.assertRaises(TypeError):
            batch_dot(doubles, a, 2, 4)


class QuantizerTests(unittest.TestCase):
    def test_code_range_and_zero_vector(self) -> None:
        scale, codes = quantize_vector_f64(array.array("f", [0.0, 0.0, 0.0]))
        self.assertEqual(scale, 0.0)
        self.assertTrue(all(c == 0 for c in codes))

        vector = array.array("f", (i * 0.13 - 4.0 for i in range(64)))
        scale, codes = quantize_vector_f64(vector)
        self.assertTrue(all(-127 <= c <= 127 for c in codes))
        self.assertGreater(scale, 0.0)


class WorkingSetTests(unittest.TestCase):
    def test_scratch_within_64mb_for_supported_dims(self) -> None:
        budget = 64 * 1024 * 1024
        for dim in (64, 128, 256, 512, 1024):
            with self.subTest(dim=dim):
                self.assertLessEqual(
                    scratch_bytes(DEFAULT_WORKERS, DEFAULT_CHUNK, dim), budget
                )


if __name__ == "__main__":
    unittest.main(verbosity=2)
