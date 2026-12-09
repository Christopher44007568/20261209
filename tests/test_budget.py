"""Budget-level tests: 10k pairs within 30 ms, 1% error, 64 MiB scratch."""

from __future__ import annotations

import array
import sys
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from qdot import SplitMix64, batch_dot, reference_batch, scratch_bytes  # noqa: E402

N = 10_000
DIM = 256
CHUNK = 1024
WORKERS = 4
LATENCY_BUDGET_MS = 30.0
ERROR_BUDGET = 0.01
WORKING_SET_BUDGET = 64 * 1024 * 1024


class BudgetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        rng = SplitMix64(0x20261209)
        total = N * DIM
        cls.a = array.array("f", (rng.next_float() for _ in range(total)))
        cls.b = array.array("f", (rng.next_float() for _ in range(total)))
        batch_dot(cls.a, cls.b, N, DIM, CHUNK, WORKERS)  # warm-up

    def test_latency_under_30ms(self) -> None:
        start = time.perf_counter()
        got = batch_dot(self.a, self.b, N, DIM, CHUNK, WORKERS)
        elapsed_ms = (time.perf_counter() - start) * 1e3
        self.assertEqual(len(got), N)
        self.assertLessEqual(elapsed_ms, LATENCY_BUDGET_MS, f"{elapsed_ms:.2f} ms")

    def test_error_under_one_percent(self) -> None:
        got = batch_dot(self.a, self.b, N, DIM, CHUNK, WORKERS)
        reference = reference_batch(self.a, self.b, N, DIM)
        worst = 0.0
        for row in range(N):
            denom = max(abs(float(reference[row])), 1e-3)
            worst = max(worst, abs(float(got[row]) - float(reference[row])) / denom)
        self.assertLessEqual(worst, ERROR_BUDGET, f"max rel error {worst:.4%}")

    def test_working_set_under_64mb(self) -> None:
        self.assertLessEqual(
            scratch_bytes(WORKERS, CHUNK, DIM), WORKING_SET_BUDGET
        )

    def test_threading_does_not_change_results(self) -> None:
        serial = batch_dot(self.a, self.b, N, DIM, CHUNK, 1)
        parallel = batch_dot(self.a, self.b, N, DIM, CHUNK, WORKERS)
        self.assertEqual(serial, parallel)


if __name__ == "__main__":
    unittest.main(verbosity=2)
