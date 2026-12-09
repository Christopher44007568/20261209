import math
import random
import time
import unittest
from decimal import Context, Decimal, ROUND_HALF_EVEN

from gradnorm import GradientNormAccumulator, StreamingGradientNorm

_EXACT = Context(
    prec=80,
    rounding=ROUND_HALF_EVEN,
    Emin=-999_999,
    Emax=999_999,
    traps=[],
)


def exact_sumsq(values):
    total = Decimal(0)
    for value in values:
        number = Decimal.from_float(float(value))
        total = _EXACT.add(total, _EXACT.multiply(number, number))
    return total


def relative_error(actual, expected):
    if expected == 0.0:
        return abs(actual)
    return abs(actual - expected) / abs(expected)


class StreamingTest(unittest.TestCase):
    def test_arbitrary_window_boundaries_match_global_norm(self):
        rng = random.Random(55)
        values = [rng.uniform(-2.0, 2.0) for _ in range(2_000)]
        stats = StreamingGradientNorm()
        start = 0
        for length in (1, 2, 3, 5, 8, 13, 21, 34, 55, 89, 144, 233, 377, 1015):
            stats.update(values[start:start + length])
            result = stats.advance_window()
            self.assertEqual(result.elements, length)
            start += length
        self.assertEqual(start, len(values))
        expected = exact_sumsq(values)
        self.assertLessEqual(
            relative_error(
                float(stats.total_sum_squares_decimal), float(expected)
            ),
            1e-8,
        )
        expected_norm = float(_EXACT.sqrt(expected))
        self.assertLessEqual(
            relative_error(stats.total_norm, expected_norm), 1e-8
        )

    def test_auto_window_size(self):
        stats = StreamingGradientNorm(window_size=3)
        self.assertIsNone(stats.update([1.0]))
        self.assertIsNone(stats.update([2.0]))
        result = stats.update([3.0])
        self.assertIsNotNone(result)
        self.assertEqual(result.index, 0)
        self.assertEqual(result.norm, math.sqrt(14.0))
        self.assertEqual(stats.window_count, 1)
        self.assertEqual(stats.pending_updates, 0)

    def test_shard_streams_merge_consistently(self):
        rng = random.Random(5055)
        windows = []
        shard_streams = [StreamingGradientNorm() for _ in range(5)]
        global_stream = StreamingGradientNorm()
        for _ in range(12):
            values = [rng.uniform(-1.0, 1.0) for _ in range(701)]
            windows.append(values)
            global_stream.update(values)
            for index, value in enumerate(values):
                shard_streams[index % len(shard_streams)].update([value])
            global_stream.advance_window()
            for shard in shard_streams:
                shard.advance_window()
        combined = StreamingGradientNorm.combine(shard_streams)
        self.assertEqual(
            combined.total_sum_squares_decimal,
            global_stream.total_sum_squares_decimal,
        )
        self.assertEqual(combined.total_norm, global_stream.total_norm)
        self.assertEqual(combined.last_norm, global_stream.last_norm)
        self.assertEqual(combined.window_count, 12)

    def test_precomputed_shard_sum_squares(self):
        stats = StreamingGradientNorm()
        stats.update_sum_squares(9.0, updates=2, elements=4)
        stats.update_sum_squares(16.0, updates=3, elements=7, shard="gpu-1")
        result = stats.advance_window()
        self.assertEqual(result.norm, 5.0)
        self.assertEqual(result.updates, 5)
        self.assertEqual(result.elements, 11)

    def test_reset_has_zero_residue_everywhere(self):
        stats = StreamingGradientNorm(window_size=2)
        stats.update([1e-200, 1e200])
        stats.update([3.0, 4.0])
        self.assertEqual(stats.window_count, 1)
        stats.reset()
        self.assertEqual(stats.current_norm, 0.0)
        self.assertEqual(stats.last_norm, 0.0)
        self.assertEqual(stats.total_norm, 0.0)
        self.assertEqual(stats.global_norm, 0.0)
        self.assertEqual(stats.window_count, 0)
        self.assertEqual(stats.pending_updates, 0)
        self.assertEqual(stats.current_sum_squares_decimal, Decimal(0))
        self.assertEqual(stats.total_sum_squares_decimal, Decimal(0))
        state = stats.state_dict()
        self.assertIsNone(state["last"])
        self.assertEqual(state["current"]["sum_squares"], "0")
        self.assertEqual(state["total"]["sum_squares"], "0")

    def test_state_round_trip_preserves_pending_and_completed(self):
        original = StreamingGradientNorm()
        original.update([1.0, 2.0])
        original.advance_window()
        original.update([3.0, 4.0])
        restored = StreamingGradientNorm.from_state(original.state_dict())
        self.assertEqual(restored.current_norm, original.current_norm)
        self.assertEqual(restored.total_norm, original.total_norm)
        self.assertEqual(restored.last_norm, original.last_norm)
        self.assertEqual(restored.window_count, original.window_count)
        self.assertLess(restored.state_bytes(), 64 * 1024)

    def test_state_size_is_bounded_with_many_shards_and_windows(self):
        stats = StreamingGradientNorm()
        for window in range(300):
            for shard in range(40):
                partial = ((window + 1) * (shard + 1)) / 1000.0
                stats.update_sum_squares(partial, shard=shard)
            stats.advance_window()
        self.assertEqual(stats.window_count, 300)
        self.assertLessEqual(stats.state_bytes(), 64 * 1024)

    def test_window_advance_latency_p99_under_five_ms(self):
        stats = StreamingGradientNorm()
        stats.update([1.0, 2.0, 3.0])
        for _ in range(20):
            stats.advance_window()
            stats.update([1.0, 2.0, 3.0])
        timings = []
        for _ in range(500):
            start = time.perf_counter_ns()
            stats.advance_window()
            timings.append(time.perf_counter_ns() - start)
            stats.update([1.0, 2.0, 3.0])
        ordered = sorted(timings)
        p99 = ordered[int(len(ordered) * 0.99) - 1]
        self.assertLess(
            p99 / 1_000_000,
            5.0,
            msg=f"window advance p99={p99 / 1_000_000:.3f} ms",
        )

    def test_empty_window_is_zero(self):
        stats = StreamingGradientNorm()
        result = stats.advance_window()
        self.assertEqual(result.norm, 0.0)
        self.assertEqual(result.sum_squares_decimal, Decimal(0))
        self.assertEqual(result.updates, 0)

    def test_mismatched_merge_is_rejected(self):
        left = StreamingGradientNorm()
        right = StreamingGradientNorm()
        right.advance_window()
        with self.assertRaises(ValueError):
            left.merge(right)

    def test_merge_does_not_mutate_peer(self):
        left = StreamingGradientNorm()
        right = StreamingGradientNorm()
        left.update([3.0])
        right.update([4.0])
        left.merge(right)
        self.assertEqual(left.current_norm, 5.0)
        self.assertEqual(right.current_norm, 4.0)

    def test_accumulators_can_be_merged_as_shards(self):
        article = GradientNormAccumulator()
        article.add_gradient([1.0, 2.0])
        stats = StreamingGradientNorm()
        stats.merge_shard(article)
        self.assertEqual(stats.current_norm, math.sqrt(5.0))


if __name__ == "__main__":
    unittest.main()
