"""Stdlib-only correctness tests for the linearpost C++ kernel.

These run with plain ``python3 -m unittest`` (no NumPy required) and pin the
semantic contract: fused bias+activation, exhaustive tail widths, empty
tensors, extreme values, validation and the in-place/batch entry points.
"""

from __future__ import annotations

import array
import math
import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import linearpost as lp
from linearpost import reference as ref


def lcg_values(count: int, seed: int, scale: float = 5.0):
    rng = random.Random(seed)
    return array.array("f", (rng.uniform(-scale, scale) for _ in range(count)))


class BasicApiTests(unittest.TestCase):
    def test_version_and_zero_scratch(self):
        self.assertEqual(lp.library_version(), "1.0.0")
        self.assertEqual(lp.kernel_scratch_bytes(), 0)

    def test_relu_bias_basic(self):
        x = array.array("f", [1.0, -2.0, 3.0, -4.0])
        bias = array.array("f", [0.5, 0.5, -1.0, -1.0])
        y = lp.apply_flat(x, bias, 1, 4, activation="relu")
        self.assertEqual(list(y), [1.5, 0.0, 2.0, 0.0])

    def test_identity_is_bias_only(self):
        x = array.array("f", [1.0, -2.0])
        bias = array.array("f", [0.25, 0.25])
        y = lp.postprocess(x, bias, "identity", shape=(1, 2))
        self.assertEqual(list(y), [1.25, -1.75])

    def test_activation_aliases_and_int_id(self):
        x = array.array("f", [-1.0, 1.0])
        b = array.array("f", [0.0, 0.0])
        for name in ("relu", "ReLU", "RELU"):
            self.assertEqual(list(lp.apply_flat(x, b, 1, 2, name)), [0.0, 1.0])
        self.assertEqual(list(lp.apply_flat(x, b, 1, 2, activation=lp.ACTIVATION_IDS["relu"])),
                         [0.0, 1.0])
        self.assertEqual(list(lp.apply_flat(x, b, 1, 2, "none")), [-1.0, 1.0])

    def test_leaky_relu_slope(self):
        x = array.array("f", [-2.0, 3.0])
        b = array.array("f", [0.0, 0.0])
        y = lp.apply_flat(x, b, 1, 2, "leaky_relu", alpha=0.1)
        self.assertAlmostEqual(y[0], -0.2, delta=1e-7)
        self.assertEqual(y[1], 3.0)

    def test_unknown_activation_raises(self):
        with self.assertRaises(ValueError):
            lp.activation_id("swish_unknown")
        with self.assertRaises(ValueError):
            lp.apply_flat(array.array("f", [1.0]), array.array("f", [0.0]), 1, 1, "nope")

    def test_unsupported_array_typecode(self):
        with self.assertRaises(TypeError):
            lp.apply_flat(array.array("i", [1, 2]), array.array("i", [1, 2]), 1, 2)


class TailParityTests(unittest.TestCase):
    """Every tail length 0..48 plus vector-boundary widths must match."""

    TAIL_WIDTHS = list(range(0, 49)) + [
        63, 64, 65, 127, 128, 129, 255, 256, 257, 1023, 1024, 1025,
    ]
    EXACT_ACTS = ("identity", "relu", "leaky_relu")
    TOL_ACTS = ("sigmoid", "tanh", "gelu")

    def test_all_tail_widths_bit_exact_for_simple_acts(self):
        for k in self.TAIL_WIDTHS:
            for n in (1, 2, 5):
                if k == 0:
                    continue
                x = lcg_values(n * k, seed=1000 + k * 10 + n)
                bias = lcg_values(k, seed=2000 + k, scale=2.0)
                for act in self.EXACT_ACTS:
                    alpha = 0.01
                    got = lp.apply_flat(x, bias, n, k, activation=act, alpha=alpha)
                    want = ref.reference_flat(x, bias, n, k, act, alpha)
                    self.assertEqual(
                        list(got), list(want),
                        f"bit mismatch act={act} n={n} k={k}",
                    )

    def test_transcendental_acts_match_within_fp32_tolerance(self):
        for act in self.TOL_ACTS:
            for k in (1, 7, 8, 9, 16, 17, 33, 65, 129):
                n = 4
                x = lcg_values(n * k, seed=3000 + k)
                bias = lcg_values(k, seed=4000 + k, scale=1.5)
                got = lp.apply_flat(x, bias, n, k, activation=act)
                want = ref.reference_flat(x, bias, n, k, act)
                worst = 0.0
                for a, bval in zip(got, want):
                    denom = max(1.0, abs(bval))
                    worst = max(worst, abs(a - bval) / denom)
                self.assertLessEqual(
                    worst, 2e-6, f"{act} k={k} relative error {worst}"
                )

    def test_f64_path_bit_exact(self):
        k = 17
        n = 6
        rng = random.Random(5)
        x = array.array("d", (rng.uniform(-5, 5) for _ in range(n * k)))
        b = array.array("d", (rng.uniform(-2, 2) for _ in range(k)))
        got = lp.apply_flat(x, b, n, k, activation="relu")
        want = ref.reference_flat(x, b, n, k, "relu", dtype="float64")
        self.assertEqual(got.typecode, "d")
        self.assertEqual(list(got), list(want))


class LargeParallelTailTests(unittest.TestCase):
    def test_parallel_path_with_partial_tail_is_bit_exact(self):
        # 2048*2049 ~= 4.2M elements crosses the OpenMP threshold
        # (n >= 4 and n*k >= 4M); K=2049 leaves one scalar tail lane after
        # the AVX2 blocks, so this exercises parallel rows AND tail handling.
        n, k = 2048, 2049
        total = n * k
        x = array.array(
            "f",
            ((i * 1103515245 + 12345) % 997 / 997.0 - 0.5 for i in range(total)),
        )
        bias = array.array(
            "f",
            ((j * 22695477 + 7) % 53 / 53.0 - 0.5 for j in range(k)),
        )
        got = lp.apply_flat(x, bias, n, k, activation="relu")
        want = ref.reference_flat(x, bias, n, k, "relu")
        self.assertEqual(got.typecode, "f")
        self.assertEqual(len(got), total)
        self.assertEqual(got, want)


class EmptyTensorTests(unittest.TestCase):
    def test_empty_shapes_are_deterministic_noop(self):
        bias9 = array.array("f", [0.25] * 9)
        cases = [
            (array.array("f"), bias9, 0, 9),
            (array.array("f"), array.array("f"), 2, 0),
            (array.array("f"), array.array("f"), 0, 0),
        ]
        for x, b, n, k in cases:
            y = lp.apply_flat(x, b, n, k, "relu")
            self.assertEqual(y.typecode, "f")
            self.assertEqual(len(y), 0)
            # Repeated empty calls stay clean.
            y2 = lp.apply_flat(x, b, n, k, "relu")
            self.assertEqual(list(y), list(y2))

    def test_postprocess_flat_requires_shape(self):
        with self.assertRaises(ValueError):
            lp.postprocess(array.array("f", [1.0]), array.array("f", [0.0]))

    def test_empty_batch_api(self):
        # One empty row-batch (n=0) and one normal micro-batch sharing the
        # same width-4 bias; the empty call is a deterministic no-op.
        bias4 = array.array("f", [1.0, 2.0, 3.0, 4.0])
        normal = array.array("f", [1.0, 2.0, 3.0, 4.0] * 3)
        out = lp.postprocess_batch(
            [(array.array("f"), (0, 4)), (normal, (3, 4))],
            bias4,
        )
        self.assertEqual(len(out), 2)
        self.assertEqual(len(out[0]), 0)
        self.assertEqual(len(out[1]), 12)
        want = ref.reference_flat(normal, bias4, 3, 4, "relu")
        self.assertEqual(list(out[1]), list(want))


class ExtremeValueTests(unittest.TestCase):
    EXTREMES = [
        0.0, -0.0, 1e-38, -1e-38,
        1.1754943508222875e-38, -1.1754943508222875e-38,
        1.401298464324817e-45, -1.401298464324817e-45,
        3.4028234663852886e38, -3.4028234663852886e38,
        1e30, -1e30, 1e-30, -1e-30,
        math.inf, -math.inf,
    ]

    def test_extremes_match_reference_and_stay_finite(self):
        k = len(self.EXTREMES)
        x = array.array("f", self.EXTREMES)
        b = array.array("f", [0.0] * k)
        for act in lp.ACTIVATIONS:
            got = lp.apply_flat(x, b, 1, k, activation=act)
            want = ref.reference_flat(x, b, 1, k, act)
            for j, (g, w) in enumerate(zip(got, want)):
                self.assertFalse(math.isnan(g), f"{act} extreme[{j}] produced NaN")
                if math.isinf(w):
                    self.assertTrue(math.isinf(g), f"{act} extreme[{j}] lost inf")
                    self.assertEqual(math.copysign(1, g), math.copysign(1, w))
                else:
                    self.assertLessEqual(
                        abs(g - w) <= max(1e-5 * max(1.0, abs(w)), 1e-6), True,
                        f"{act} extreme[{j}] g={g} w={w}",
                    )

    def test_max_plus_max_overflows_to_inf_relu(self):
        x = array.array("f", [3.4028234663852886e38])
        b = array.array("f", [3.4028234663852886e38])
        y = lp.apply_flat(x, b, 1, 1, "relu")
        self.assertTrue(math.isinf(y[0]) and y[0] > 0)

    def test_negative_extreme_relu_is_zero(self):
        x = array.array("f", [-3.4028234663852886e38])
        b = array.array("f", [0.0])
        y = lp.apply_flat(x, b, 1, 1, "relu")
        self.assertEqual(y[0], 0.0)


class InPlaceAndBatchTests(unittest.TestCase):
    def test_inplace_array_matches_reference(self):
        k, n = 13, 4
        x = lcg_values(n * k, seed=77)
        b = lcg_values(k, seed=88, scale=2.0)
        snapshot = array.array("f", x)
        returned = lp.postprocess_inplace(x, b, "relu")
        self.assertIs(returned, x)
        want = ref.reference_flat(snapshot, b, n, k, "relu")
        self.assertEqual(list(x), list(want))

    def test_functional_does_not_mutate_input(self):
        x = lcg_values(20, seed=9)
        b = lcg_values(5, seed=10)
        snapshot = array.array("f", x)
        y = lp.apply_flat(x, b, 4, 5, "relu")
        self.assertEqual(list(x), list(snapshot))
        self.assertEqual(len(y), 20)

    def test_out_buffer_is_fully_written(self):
        x = lcg_values(36, seed=11)
        b = lcg_values(9, seed=12)
        out = array.array("f", [float("nan")] * 36)
        returned = lp.apply_flat(x, b, 4, 9, "relu", out=out)
        self.assertIs(returned, out)
        want = ref.reference_flat(x, b, 4, 9, "relu")
        self.assertEqual(list(out), list(want))
        self.assertFalse(any(math.isnan(v) for v in out))

    def test_batch_api_flat_tuples(self):
        b = lcg_values(6, seed=21, scale=1.0)
        batches = []
        for n, k, seed in [(2, 6, 1), (5, 6, 2), (1, 6, 3)]:
            batches.append((lcg_values(n * k, seed=seed), (n, k)))
        outs = lp.postprocess_batch(batches, b, "relu")
        self.assertEqual(len(outs), 3)
        for (buf, (n, k)), out in zip(batches, outs):
            want = ref.reference_flat(buf, b, n, k, "relu")
            self.assertEqual(list(out), list(want))

    def test_repeated_calls_are_deterministic(self):
        x = lcg_values(1000, seed=31)
        b = lcg_values(40, seed=32)
        first = lp.apply_flat(x, b, 25, 40, "gelu")
        for _ in range(5):
            again = lp.apply_flat(x, b, 25, 40, "gelu")
            self.assertEqual(list(first), list(again))


class ValidationTests(unittest.TestCase):
    def test_length_mismatches(self):
        with self.assertRaises(ValueError):
            lp.apply_flat(array.array("f", [1.0]), array.array("f", [0.0]), 2, 1)
        with self.assertRaises(ValueError):
            lp.apply_flat(array.array("f", [1.0, 2.0]), array.array("f", [0.0]), 1, 2)
        with self.assertRaises(ValueError):
            lp.apply_flat(array.array("f", [1.0]), array.array("f", [0.0]), -1, 1)
        with self.assertRaises(ValueError):
            lp.apply_flat(array.array("f", [1.0]), array.array("f", [0.0]), 1, -1)

    def test_out_wrong_size_or_type(self):
        x = array.array("f", [1.0, 2.0])
        b = array.array("f", [0.0, 0.0])
        with self.assertRaises(ValueError):
            lp.apply_flat(x, b, 1, 2, out=array.array("f", [0.0]))
        with self.assertRaises(TypeError):
            lp.apply_flat(x, b, 1, 2, out=[0.0, 0.0])

    def test_bias_dtype_mismatch(self):
        with self.assertRaises(TypeError):
            lp.apply_flat(array.array("f", [1.0]), array.array("d", [0.0]), 1, 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
