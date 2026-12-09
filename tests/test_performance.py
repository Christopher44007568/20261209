from __future__ import annotations

import unittest

from benchmarks.benchmark import latency_benchmark, memory_peak


class PerformanceGateTests(unittest.TestCase):
    def test_p95_is_below_200ms(self) -> None:
        report = latency_benchmark(samples=50, patch_count=20)
        self.assertLess(report["p95_ms"], 200.0)

    def test_completed_parts_do_not_accumulate(self) -> None:
        small = memory_peak(300)
        large = memory_peak(1_200)
        growth = large["peak_bytes"] - small["peak_bytes"]
        self.assertLess(growth, 256 * 1024)


if __name__ == "__main__":
    unittest.main()
