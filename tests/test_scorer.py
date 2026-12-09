"""The single and batched scorer entry points must return identical logits."""

from __future__ import annotations

import unittest

from batch_beam import ToyLanguageModelScorer


class ScorerParityTests(unittest.TestCase):
    def test_single_and_batch_logits_are_bit_identical(self) -> None:
        single = ToyLanguageModelScorer(vocab_size=16, seed=42)
        batched = ToyLanguageModelScorer(vocab_size=16, seed=42)
        contexts = [(1, 2, 3), (), (7, 0), (1, 2, 3), (9, 9, 9, 9)]

        one_at_a_time = [single.score_single(context) for context in contexts]
        all_at_once = batched.score_many(contexts)

        self.assertEqual(len(all_at_once), len(contexts))
        for left, right in zip(one_at_a_time, all_at_once):
            self.assertEqual(left, right)

    def test_empty_batch_returns_empty_rows(self) -> None:
        scorer = ToyLanguageModelScorer(vocab_size=8)
        self.assertEqual(scorer.score_many([]), [])

    def test_dispatch_amortisation(self) -> None:
        scorer = ToyLanguageModelScorer(
            vocab_size=8, dispatch_cost=100, prefix_cost=10
        )
        contexts = [(index,) for index in range(8)]
        scorer.score_many(contexts)
        self.assertEqual(scorer.batch_calls, 1)
        self.assertEqual(scorer.rows_scored, 8)
        # One dispatch for the batch rather than one per context.
        self.assertEqual(scorer.work_units, 100 + 8 * 10)


if __name__ == "__main__":
    unittest.main()
