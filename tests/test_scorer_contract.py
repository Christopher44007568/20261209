"""Scorer row-ordering contract and malformed-batch guards."""

from __future__ import annotations

import unittest

from batch_beam import BatchBeamSearch, Request, ToyLanguageModelScorer


class ShortRowScorer:
    def __init__(self, vocab_size: int) -> None:
        self._inner = ToyLanguageModelScorer(vocab_size)

    def score_single(self, context):
        return self._inner.score_single(context)

    def score_many(self, contexts):
        return self._inner.score_many(contexts)[:-1]


class ScorerContractTests(unittest.TestCase):
    def test_misaligned_rows_are_detected_when_count_is_wrong(self) -> None:
        requests = [
            Request(request_id=index, prompt=(1,), beam_width=3, max_new_tokens=3)
            for index in range(3)
        ]
        with self.assertRaises(RuntimeError):
            BatchBeamSearch(ShortRowScorer(10)).run_all(requests)

    def test_order_preserving_scorer_runs_successfully(self) -> None:
        requests = [
            Request(request_id=index, prompt=(1, 2), beam_width=3, max_new_tokens=3)
            for index in range(3)
        ]
        results = BatchBeamSearch(ToyLanguageModelScorer(10)).run_all(requests)
        self.assertEqual(set(results), {0, 1, 2})

    def test_invalid_micro_batch_size_is_rejected(self) -> None:
        requests = [
            Request(request_id=0, prompt=(1,), beam_width=3, max_new_tokens=2)
        ]
        executor = BatchBeamSearch(
            ToyLanguageModelScorer(8), micro_batch_size=0
        )
        with self.assertRaises(ValueError):
            executor.run_all(requests)


if __name__ == "__main__":
    unittest.main()
