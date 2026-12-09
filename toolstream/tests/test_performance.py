from __future__ import annotations

import time
import unittest

from benchmarks.bench_interleaved import assemble
from benchmarks.workload import make_calls, make_events


class PerformanceTests(unittest.TestCase):
    def test_100_interactions_meet_latency_target(self) -> None:
        rounds = 100
        threshold_ms = 150.0
        prepared = []
        expected = []
        for round_no in range(rounds):
            calls = make_calls(8, round_no)
            expected.append({call.slot: call.id for call in calls})
            prepared.append(make_events(calls, seed=round_no))

        under_threshold = 0
        for round_no, events in enumerate(prepared):
            started = time.perf_counter_ns()
            count, ids = assemble(events)
            elapsed_ms = (time.perf_counter_ns() - started) / 1_000_000
            self.assertEqual(count, 8)
            self.assertEqual(ids, expected[round_no])
            if elapsed_ms < threshold_ms:
                under_threshold += 1

        self.assertGreaterEqual(under_threshold, 95)


if __name__ == "__main__":
    unittest.main()
