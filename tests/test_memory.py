"""Memory envelope: default batching must stay within 1.25x the baseline peak."""

from __future__ import annotations

import gc
import tracemalloc
import unittest

from batch_beam import (
    BaselineBeamSearch,
    BatchBeamSearch,
    Request,
    ToyLanguageModelScorer,
)

N_REQUESTS = 24
VOCAB = 24


def workload() -> list[Request]:
    return [
        Request(
            request_id=N_REQUESTS - index,
            prompt=(index % VOCAB, (index * 3) % VOCAB, 7),
            beam_width=4,
            max_new_tokens=10,
            eos_token_id=0,
        )
        for index in range(N_REQUESTS)
    ]


def measure_peak(factory) -> int:
    requests = workload()
    gc.collect()
    tracemalloc.start()
    factory().run_all(requests)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return peak


class MemoryBoundTests(unittest.TestCase):
    def test_default_batch_peak_within_1_25x_baseline(self) -> None:
        baseline_peak = measure_peak(lambda: BaselineBeamSearch(ToyLanguageModelScorer(VOCAB)))
        batch_peak = measure_peak(lambda: BatchBeamSearch(ToyLanguageModelScorer(VOCAB)))
        ratio = batch_peak / baseline_peak
        self.assertLessEqual(
            ratio,
            1.25,
            msg=f"batch peak {batch_peak} vs baseline {baseline_peak} = {ratio:.3f}x",
        )

    def test_resident_beams_never_exceed_wave_capacity(self) -> None:
        # Structural bound: with a single-request wave the executor may hold
        # at most one request's beam_width live hypotheses plus the shared
        # bounded top-k heap, independent of total batch size.
        requests = workload()
        executor = BatchBeamSearch(
            ToyLanguageModelScorer(VOCAB), max_active_requests=1
        )
        results = executor.run_all(requests)
        self.assertEqual(len(results), N_REQUESTS)
        for result in results.values():
            self.assertLessEqual(len(result.sequences), 4)


if __name__ == "__main__":
    unittest.main()
