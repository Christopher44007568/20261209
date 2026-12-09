"""Cross-batch residue and tail-block pollution tests.

The scenario from the acceptance brief: empty tensors, widths shorter than
one SIMD block, and adjacent batches executed back-to-back must produce exactly
the reference values and must never leave previous-batch data in the logical
output or write past the end of a batch.
"""

from __future__ import annotations

import array
import ctypes
import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import linearpost as lp
from linearpost import reference as ref
from linearpost._native import _lib


class PoisonedOutputTests(unittest.TestCase):
    def test_every_logical_element_is_overwritten(self):
        rng = random.Random(20261209)
        for k in list(range(1, 41)) + [63, 64, 65, 127, 128, 129]:
            n = rng.randint(1, 6)
            x = array.array("f", (rng.uniform(-6, 6) for _ in range(n * k)))
            b = array.array("f", (rng.uniform(-3, 3) for _ in range(k)))
            # Fill the destination with NaN: any unwritten lane stays NaN and
            # fails the exact comparison against the finite reference.
            out = array.array("f", [float("nan")] * (n * k))
            got = lp.apply_flat(x, b, n, k, activation="relu", out=out)
            want = ref.reference_flat(x, b, n, k, "relu")
            self.assertEqual(list(got), list(want), f"residue/unwritten k={k} n={n}")

    def test_back_to_back_width_cycle_matches_reference(self):
        rng = random.Random(424242)
        widths = [9, 8, 17, 1, 16, 33, 7, 64, 5, 129, 4, 3, 2, 40]
        bias_pool = array.array("f", (rng.uniform(-2, 2) for _ in range(max(widths))))
        for round_id in range(3):
            for k in widths:
                n = rng.randint(1, 5)
                x = array.array("f", (rng.uniform(-5, 5) for _ in range(n * k)))
                bias = bias_pool[:k]
                out = array.array("f", [float("nan")] * (n * k))
                got = lp.apply_flat(x, bias, n, k, "relu", out=out)
                want = ref.reference_flat(x, bias, n, k, "relu")
                self.assertEqual(list(got), list(want),
                                 f"round={round_id} k={k} n={n}")

    def test_stress_200_random_adjacent_batches(self):
        rng = random.Random(99)
        for _ in range(200):
            k = rng.choice([1, 2, 3, 7, 8, 9, 15, 16, 17, 31, 32, 33,
                            rng.randint(1, 70)])
            n = rng.randint(0, 8)
            if n == 0:
                x = array.array("f")
                bias = array.array("f", (rng.uniform(-1, 1) for _ in range(k)))
                y = lp.apply_flat(x, bias, 0, k, "relu")
                self.assertEqual(len(y), 0)
                continue
            x = array.array("f", (rng.uniform(-10, 10) for _ in range(n * k)))
            bias = array.array("f", (rng.uniform(-1, 1) for _ in range(k)))
            got = lp.apply_flat(x, bias, n, k, "relu")
            want = ref.reference_flat(x, bias, n, k, "relu")
            self.assertEqual(list(got), list(want))


class ABIChannelCanaryTests(unittest.TestCase):
    """Directly call the C ABI with guard slots around the logical buffers."""

    def _call_with_guards(self, n: int, k: int, act: int = 1):
        guard_value = 987654.25
        total_x = n * k + 8
        total_y = n * k + 8
        x = (ctypes.c_float * total_x)()
        y = (ctypes.c_float * total_y)()
        b = (ctypes.c_float * k)()
        for i in range(n * k):
            x[i] = ((i * 37) % 19) - 9.0 + 0.25
            y[i] = float("nan")
        for j in range(k):
            b[j] = (j % 7) - 3.0
        for t in range(8):
            x[n * k + t] = guard_value
            y[n * k + t] = guard_value

        rc = _lib.linearpost_apply(
            ctypes.cast(x, ctypes.c_void_p), n, k,
            ctypes.cast(b, ctypes.c_void_p),
            ctypes.cast(y, ctypes.c_void_p),
            0, act, 0.01, k, k,
        )
        self.assertEqual(rc, 0)
        for t in range(8):
            self.assertEqual(y[n * k + t], guard_value,
                             f"output guard {t} overwritten for n={n} k={k}")
            self.assertEqual(x[n * k + t], guard_value,
                             f"input guard {t} changed for n={n} k={k}")
        # Logical outputs match the independent scalar expectation.
        for r in range(n):
            for j in range(k):
                z = x[r * k + j] + b[j]
                want = z if z >= 0 else 0.0
                self.assertEqual(ctypes.c_float(y[r * k + j]).value,
                                 ctypes.c_float(want).value)

    def test_canary_across_tail_widths(self):
        for k in (1, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65):
            for n in (1, 2, 4):
                with self.subTest(n=n, k=k):
                    self._call_with_guards(n, k)

    def test_canary_strided_rows_keep_padding(self):
        n, k, ldy = 3, 9, 12
        x = (ctypes.c_float * (n * k))()
        y = (ctypes.c_float * (n * ldy))()
        b = (ctypes.c_float * k)()
        for i in range(n * k):
            x[i] = (i % 5) - 2.0
        for j in range(k):
            b[j] = 0.5
        sentinel = -424242.0
        for i in range(n * ldy):
            y[i] = sentinel
        rc = _lib.linearpost_apply(
            ctypes.cast(x, ctypes.c_void_p), n, k,
            ctypes.cast(b, ctypes.c_void_p),
            ctypes.cast(y, ctypes.c_void_p),
            0, 1, 0.0, k, ldy,
        )
        self.assertEqual(rc, 0)
        for r in range(n):
            for p in range(k, ldy):
                self.assertEqual(y[r * ldy + p], sentinel,
                                 f"row {r} padding lane {p} polluted")


class BatchSequenceIsolationTests(unittest.TestCase):
    def test_same_width_micro_batches_share_bias(self):
        # Realistic Python batch usage: several micro-batches with the same
        # feature width and one shared layer bias, executed back-to-back.
        k = 16
        bias = array.array("f", (0.5 * (j % 5) - 1.0 for j in range(k)))
        rng = random.Random(7)
        specs = [1, 4, 2, 7, 3, 1]
        batches = []
        for n in specs:
            x = array.array("f", (rng.uniform(-4, 4) for _ in range(n * k)))
            batches.append((x, (n, k)))
        outs = lp.postprocess_batch(batches, bias, "relu")
        for (x, (n, k)), out in zip(batches, outs):
            want = ref.reference_flat(x, bias, n, k, "relu")
            self.assertEqual(list(out), list(want))

    def test_varying_widths_back_to_back_isolated(self):
        # Different layers/widths in one process: each call uses its own bias
        # prefix; no call may observe tail state from the previous width.
        rng = random.Random(11)
        for k in (1, 8, 9, 16, 17, 33):
            n = rng.randint(1, 5)
            x = array.array("f", (rng.uniform(-4, 4) for _ in range(n * k)))
            bias = array.array("f", (rng.uniform(-1, 1) for _ in range(k)))
            y = lp.postprocess(x, bias, "relu", shape=(n, k))
            want = ref.reference_flat(x, bias, n, k, "relu")
            self.assertEqual(list(y), list(want))


if __name__ == "__main__":
    unittest.main(verbosity=2)
