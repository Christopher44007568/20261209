import math
import random
import unittest
from decimal import Context, Decimal, ROUND_HALF_EVEN

from gradnorm import GradientNormAccumulator

_EXACT = Context(
    prec=80,
    rounding=ROUND_HALF_EVEN,
    Emin=-999_999,
    Emax=999_999,
    traps=[],
)


def exact_norm(values):
    total = Decimal(0)
    for value in values:
        number = Decimal.from_float(float(value))
        total = _EXACT.add(total, _EXACT.multiply(number, number))
    if not total:
        return 0.0
    return float(_EXACT.sqrt(total))


def relative_error(actual, expected):
    if expected == 0.0:
        return abs(actual)
    return abs(actual - expected) / abs(expected)


class AccumulatorTest(unittest.TestCase):
    def test_known_pythagorean_norm(self):
        accumulator = GradientNormAccumulator()
        accumulator.add_gradient([3.0, 4.0])
        self.assertEqual(accumulator.norm, 5.0)
        self.assertEqual(accumulator.updates, 1)
        self.assertEqual(accumulator.elements, 2)

    def test_shard_merge_matches_global_exact_state(self):
        rng = random.Random(20261209)
        values = [rng.uniform(-1.0, 1.0) for _ in range(10_000)]
        global_state = GradientNormAccumulator()
        global_state.add_gradient(values)
        shards = []
        start = 0
        for length in (1, 7, 31, 333, 997, 8631):
            shard = GradientNormAccumulator()
            shard.add_gradient(values[start:start + length])
            shards.append(shard)
            start += length
        combined = GradientNormAccumulator()
        for shard in reversed(shards):
            combined.merge(shard)
        expected = global_state.sum_squares_decimal
        self.assertLessEqual(
            relative_error(
                float(combined.sum_squares_decimal), float(expected)
            ),
            1e-8,
        )
        self.assertLessEqual(
            relative_error(combined.norm, global_state.norm), 1e-8
        )

    def test_pathological_tiny_additions_keep_precision(self):
        values = [1e8] + [1.0] * 200_000
        accumulator = GradientNormAccumulator()
        accumulator.add_gradient(values)
        expected = exact_norm(values)
        self.assertLess(relative_error(accumulator.norm, expected), 1e-8)
        self.assertGreater(accumulator.norm, 1e8)

    def test_wide_magnitude_range(self):
        values = [1e300, 1e-300, 3.5, -2.25]
        accumulator = GradientNormAccumulator()
        accumulator.add_gradient(values)
        expected = exact_norm(values)
        self.assertLessEqual(relative_error(accumulator.norm, expected), 1e-8)

    def test_scale_and_zero_scale(self):
        base = GradientNormAccumulator()
        base.add_gradient([1.0, 2.0])
        scaled = GradientNormAccumulator()
        scaled.add_gradient([1.0, 2.0], scale=9.0)
        zero = GradientNormAccumulator()
        zero.add_gradient([1.0, 2.0], scale=0)
        self.assertEqual(scaled.norm, 3.0 * base.norm)
        self.assertEqual(zero.norm, 0.0)
        self.assertEqual(zero.sum_squares_decimal, Decimal(0))

    def test_precomputed_partial_merge(self):
        a = GradientNormAccumulator()
        a.add_sum_squares(9.0, updates=2, elements=4)
        b = GradientNormAccumulator()
        b.add_sum_squares(16.0, updates=3, elements=7)
        a.merge(b)
        self.assertEqual(a.norm, 5.0)
        self.assertEqual(a.updates, 5)
        self.assertEqual(a.elements, 11)

    def test_reset_has_zero_residue(self):
        accumulator = GradientNormAccumulator()
        accumulator.add_gradient([1e-200, 1e200])
        accumulator.reset()
        self.assertEqual(accumulator.norm, 0.0)
        self.assertEqual(accumulator.sum_squares_decimal, Decimal(0))
        self.assertEqual(accumulator.updates, 0)
        self.assertEqual(accumulator.elements, 0)
        self.assertEqual(accumulator.state_dict()["sum_squares"], "0")

    def test_state_round_trip(self):
        original = GradientNormAccumulator()
        original.add_gradient([1.25, -2.5, 3.75])
        restored = GradientNormAccumulator.from_state(original.state_dict())
        self.assertEqual(restored.norm, original.norm)
        self.assertEqual(
            restored.sum_squares_decimal, original.sum_squares_decimal
        )
        self.assertEqual(restored.updates, original.updates)
        self.assertLess(original.state_bytes(), 64 * 1024)

    def test_rejects_non_finite_values(self):
        accumulator = GradientNormAccumulator()
        for value in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    accumulator.add_gradient([value])

    def test_empty_gradient_norm_is_zero(self):
        accumulator = GradientNormAccumulator()
        accumulator.add_gradient([])
        self.assertEqual(accumulator.norm, 0.0)
        self.assertTrue(math.isfinite(accumulator.norm))


if __name__ == "__main__":
    unittest.main()
