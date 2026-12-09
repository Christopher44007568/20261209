"""Out-of-order request ids and deterministic tie-breaking."""

from __future__ import annotations

import unittest

from batch_beam import (
    BaselineBeamSearch,
    BatchBeamSearch,
    FixedLogitsScorer,
    Request,
    ToyLanguageModelScorer,
)


class OutOfOrderIdTests(unittest.TestCase):
    def test_arbitrary_hashable_ids_are_preserved(self) -> None:
        ids = [99, -7, "zeta", 0, 42, (1, 2), None, "alpha", 5]
        requests = [
            Request(request_id=rid, prompt=(1, 2), beam_width=3, max_new_tokens=5, eos_token_id=0)
            for rid in ids
        ]
        baseline = BaselineBeamSearch(ToyLanguageModelScorer(12)).run_all(requests)
        batched = BatchBeamSearch(ToyLanguageModelScorer(12), max_active_requests=2).run_all(
            requests
        )
        self.assertEqual(set(batched), set(ids))
        self.assertEqual(set(batched), set(baseline))
        for rid in ids:
            self.assertEqual(batched[rid].request_id, rid)
            self.assertEqual(batched[rid].scores, baseline[rid].scores)
            self.assertEqual(batched[rid].sequences, baseline[rid].sequences)

    def test_shuffled_input_order_gives_same_output(self) -> None:
        requests_a = [
            Request(request_id=index, prompt=(index % 6,), beam_width=4, max_new_tokens=6)
            for index in range(10)
        ]
        requests_b = list(reversed(requests_a))
        scorer_a = BatchBeamSearch(ToyLanguageModelScorer(10, seed=3))
        scorer_b = BatchBeamSearch(ToyLanguageModelScorer(10, seed=3))
        result_a = scorer_a.run_all(requests_a)
        result_b = scorer_b.run_all(requests_b)
        self.assertEqual(set(result_a), set(result_b))
        for request_id in result_a:
            self.assertEqual(result_a[request_id].sequences, result_b[request_id].sequences)
            self.assertEqual(result_a[request_id].scores, result_b[request_id].scores)

    def test_duplicate_ids_are_rejected(self) -> None:
        requests = [
            Request(request_id=1, prompt=(1,), beam_width=2, max_new_tokens=2),
            Request(request_id=1, prompt=(2,), beam_width=2, max_new_tokens=2),
        ]
        with self.assertRaises(ValueError):
            BatchBeamSearch(ToyLanguageModelScorer(8)).run_all(requests)


class TieBreakTests(unittest.TestCase):
    def test_full_tie_resolved_by_lexicographic_token_order(self) -> None:
        # Every continuation has identical log-probability, so ranking must
        # fall back to the lexicographically smallest token sequence.
        scorer = FixedLogitsScorer(uniform_vocab_size=4)
        request = Request(request_id="tie", prompt=(9,), beam_width=4, max_new_tokens=3)
        baseline = BaselineBeamSearch(scorer).search(request)
        batched = BatchBeamSearch(FixedLogitsScorer(uniform_vocab_size=4)).run_all([request])[
            "tie"
        ]
        expected_sequences = (
            (9, 0, 0, 0),
            (9, 0, 0, 1),
            (9, 0, 0, 2),
            (9, 0, 0, 3),
        )
        self.assertEqual(baseline.sequences, expected_sequences)
        self.assertEqual(batched.sequences, expected_sequences)
        self.assertEqual(len(set(batched.scores)), 1)
        self.assertEqual(batched.scores, baseline.scores)

    def test_tie_break_is_stable_across_wave_sizes(self) -> None:
        scorer = FixedLogitsScorer(uniform_vocab_size=3)
        requests = [
            Request(request_id=index, prompt=(1,), beam_width=3, max_new_tokens=4)
            for index in range(6)
        ]
        reference = BatchBeamSearch(
            FixedLogitsScorer(uniform_vocab_size=3), max_active_requests=6
        ).run_all(requests)
        for wave in (1, 2, 3):
            other = BatchBeamSearch(
                FixedLogitsScorer(uniform_vocab_size=3), max_active_requests=wave
            ).run_all(requests)
            for request_id in reference:
                self.assertEqual(
                    other[request_id].sequences, reference[request_id].sequences
                )

    def test_partial_tie_keeps_higher_score_first(self) -> None:
        # Token 1 is strictly better than the rest, which remain tied.
        logits = [0.0, 5.0, 0.0, 0.0]
        scorer = FixedLogitsScorer(uniform_vocab_size=4)
        scorer.logits_by_context[(2,)] = logits
        request = Request(request_id="p", prompt=(2,), beam_width=3, max_new_tokens=1)
        result = BatchBeamSearch(scorer).run_all([request])["p"]
        self.assertEqual(result.sequences[0], (2, 1))
        self.assertGreater(result.scores[0], result.scores[1])
        self.assertEqual(result.scores[1], result.scores[2])
        self.assertEqual(result.sequences[1], (2, 0))


if __name__ == "__main__":
    unittest.main()
