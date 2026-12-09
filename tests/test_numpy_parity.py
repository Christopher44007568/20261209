"""NumPy differential tests for the Python ndarray API.

Skipped automatically when NumPy is not installed. When the benchmark/check
environment exposes the machine's user site-packages, run the whole suite with
the matching ``PYTHONPATH`` (see scripts/check.sh).
"""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

try:
    import numpy as np

    HAVE_NUMPY = True
except ImportError:  # pragma: no cover - environment dependent
    np = None
    HAVE_NUMPY = False


@unittest.skipUnless(HAVE_NUMPY, "NumPy is not installed")
class NumpyParityTests(unittest.TestCase):
    def setUp(self):
        from linearpost.numpy_ref import numpy_postprocess

        self.numpy_postprocess = numpy_postprocess
        self.rng = np.random.default_rng(20261209)

    def test_relu_and_identity_bit_exact_all_tails(self):
        for k in list(range(0, 49)) + [63, 64, 65, 127, 128, 129, 257]:
            if k == 0:
                continue
            for n in (1, 3, 9):
                x = self.rng.standard_normal((n, k)).astype(np.float32)
                b = self.rng.standard_normal(k).astype(np.float32)
                for act in ("relu", "identity"):
                    y = lp_post(x, b, act)
                    ref = self.numpy_postprocess(x, b, act)
                    self.assertEqual(y.dtype, np.float32)
                    self.assertEqual(y.shape, (n, k))
                    self.assertTrue(
                        np.array_equal(y, ref, equal_nan=True),
                        f"bit mismatch act={act} n={n} k={k}",
                    )

    def test_all_activations_random_parity(self):
        for act in ("relu", "leaky_relu", "sigmoid", "tanh", "gelu"):
            for k in (1, 8, 9, 16, 17, 33, 65):
                x = self.rng.standard_normal((12, k)).astype(np.float32) * 3.0
                b = self.rng.standard_normal(k).astype(np.float32) * 0.5
                y = lp_post(x, b, act, alpha=0.01)
                ref = self.numpy_postprocess(x, b, act, alpha=0.01)
                np.testing.assert_allclose(
                    y, ref, rtol=2e-6, atol=2e-6,
                    err_msg=f"activation={act} k={k}",
                )
                self.assertFalse(np.isnan(y).any(), f"NaN in {act}")

    def test_float64_parity(self):
        x = self.rng.standard_normal((7, 17)).astype(np.float64)
        b = self.rng.standard_normal(17).astype(np.float64)
        y = lp_post(x, b, "relu")
        self.assertEqual(y.dtype, np.float64)
        np.testing.assert_array_equal(y, np.maximum(x + b, 0.0))

    def test_empty_numpy_tensors(self):
        for shape, b_len in [((0, 9), 9), ((4, 0), 0), ((0, 0), 0)]:
            x = np.empty(shape, dtype=np.float32)
            b = np.zeros(b_len, dtype=np.float32)
            y = lp_post(x, b, "relu")
            self.assertEqual(y.shape, shape)
            self.assertEqual(y.dtype, np.float32)

    def test_extreme_values_match_numpy_semantics(self):
        fin = np.array([
            0.0, -0.0, 1e-38, -1e-38, np.finfo(np.float32).smallest_subnormal,
            np.finfo(np.float32).max, -np.finfo(np.float32).max, 1e30, -1e30,
        ], dtype=np.float32)
        b = np.zeros(fin.shape, dtype=np.float32)
        y = lp_post(fin, b, "relu")
        ref = np.maximum(fin + b, np.float32(0.0))
        np.testing.assert_array_equal(y, ref)

        # FLT_MAX + FLT_MAX overflows to +inf exactly like NumPy.
        big = np.array([np.finfo(np.float32).max], dtype=np.float32)
        y = lp_post(big, big, "relu")
        self.assertTrue(np.isinf(y[0]) and y[0] > 0)

        # All activations remain NaN-free on finite extremes.
        for act in ("identity", "relu", "leaky_relu", "sigmoid", "tanh", "gelu"):
            y = lp_post(fin, b, act)
            self.assertFalse(np.isnan(y).any(), f"{act} produced NaN on extremes")

    def test_out_parameter_writes_into_caller_buffer(self):
        x = self.rng.standard_normal((5, 11)).astype(np.float32)
        b = self.rng.standard_normal(11).astype(np.float32)
        out = np.full((5, 11), np.nan, dtype=np.float32)
        y = lp_post(x, b, "relu", out=out)
        self.assertIs(y, out)
        np.testing.assert_array_equal(out, np.maximum(x + b, 0))

    def test_inplace_numpy(self):
        x = self.rng.standard_normal((4, 13)).astype(np.float32)
        b = self.rng.standard_normal(13).astype(np.float32)
        snapshot = x.copy()
        returned = lp_inplace(x, b, "relu")
        self.assertIs(returned, x)
        np.testing.assert_array_equal(x, np.maximum(snapshot + b, 0))

    def test_non_contiguous_view_is_supported(self):
        base = self.rng.standard_normal((8, 24)).astype(np.float32)
        view = base[:, ::3]  # shape (8, 8), non-contiguous columns
        self.assertFalse(view.flags.c_contiguous)
        b = self.rng.standard_normal(8).astype(np.float32)
        y = lp_post(view, b, "relu")
        np.testing.assert_array_equal(y, np.maximum(np.ascontiguousarray(view) + b, 0))

    def test_3d_batch_api(self):
        batch = self.rng.standard_normal((3, 4, 9)).astype(np.float32)
        b = self.rng.standard_normal(9).astype(np.float32)
        outs = lp_batch(batch, b, "relu")
        self.assertEqual(len(outs), 3)
        for i, y in enumerate(outs):
            np.testing.assert_array_equal(y, np.maximum(batch[i] + b, 0))

    def test_back_to_back_numpy_batches_no_residue(self):
        b = self.rng.standard_normal(129).astype(np.float32)
        for round_id in range(5):
            for k in (1, 8, 9, 16, 17, 32, 33, 64, 65, 128, 129):
                n = self.rng.integers(1, 6)
                x = self.rng.standard_normal((int(n), k)).astype(np.float32)
                out = np.full((int(n), k), np.nan, dtype=np.float32)
                y = lp_post(x, b[:k], "relu", out=out)
                self.assertIs(y, out)
                np.testing.assert_array_equal(y, np.maximum(x + b[:k], 0),
                                               err_msg=f"round={round_id} k={k}")

    def test_repeated_calls_bit_identical(self):
        x = self.rng.standard_normal((32, 100)).astype(np.float32)
        b = self.rng.standard_normal(100).astype(np.float32)
        first = lp_post(x, b, "gelu")
        for _ in range(3):
            np.testing.assert_array_equal(lp_post(x, b, "gelu"), first)

    def test_large_parallel_kernel_bit_exact(self):
        # Crosses the native OpenMP threshold and uses a width with a tail.
        n, k = 2048, 2049
        x = self.rng.standard_normal((n, k)).astype(np.float32)
        b = self.rng.standard_normal(k).astype(np.float32)
        y = lp_post(x, b, "relu")
        np.testing.assert_array_equal(y, np.maximum(x + b, np.float32(0.0)))


def lp_post(*args, **kwargs):
    import linearpost as lp

    return lp.postprocess(*args, **kwargs)


def lp_inplace(*args, **kwargs):
    import linearpost as lp

    return lp.postprocess_inplace(*args, **kwargs)


def lp_batch(*args, **kwargs):
    import linearpost as lp

    return lp.postprocess_batch(*args, **kwargs)


if __name__ == "__main__":
    unittest.main(verbosity=2)
