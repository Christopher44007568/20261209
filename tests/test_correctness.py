"""Per-request parity between the batched executor and the single-request baseline."""

from __future__ import annotations

import unittest

from batch_beam import (
    BaselineBeamSearch,
    BatchBeamSearch,
    BeamResult,
    Request,
    ToyLanguageModelScorer,
)

VOCAB = 20


def build_requests(count: int) -> list[Request]:
    requests: list[Request] = []
    for index in range(count):
        requests.append(
            Request(
                request_id=1000 - index,
                prompt=(index % VOCAB, (index * 5) % VOCAB, (index + 2) % VOCAB),
                beam_width=1 + index % 5,
                max_new_tokens=1 + index % 7,
                eos_token_id=0,
            )
        )
    return requests


def assert_results_equal(
    testcase: unittest.TestCase,
    baseline: dict[object, BeamResult],
    batched: dict[object, BeamResult],
) -> None:
    testcase.assertEqual(set(baseline), set(batched))
    for request_id, expected in baseline.items():
        actual = batched[request_id]
        testcase.assertEqual(actual.request_id, request_id)
        testcase.assertEqual(actual.sequences, expected.sequences)
        # Exact float equality: both paths run the same log-softmax and the
        # same additions in the same order.
        testcase.assertEqual(actual.scores, expected.scores)
        testcase.assertEqual(len(actual.sequences), len(actual.scores))
        for sequence, score in zip(actual.sequences, actual.scores):
            testcase.assertIsInstance(score, float)
            testcase.assertTrue(all(isinstance(token, int) for token in sequence))


class CorrectnessTests(unittest.TestCase):
    def test_batched_matches_single_request(self) -> None:
        requests = build_requests(24)
        baseline = BaselineBeamSearch(ToyLanguageModelScorer(VOCAB)).run_all(requests)
        batched = BatchBeamSearch(ToyLanguageModelScorer(VOCAB)).run_all(requests)
        assert_results_equal(self, baseline, batched)

    def test_invariant_under_wave_and_micro_batch_size(self) -> None:
        requests = build_requests(12)
        reference = BaselineBeamSearch(ToyLanguageModelScorer(VOCAB)).run_all(requests)
        for wave in (1, 2, 3, 12):
            for micro in (None, 2, 5):
                scorer = ToyLanguageModelScorer(VOCAB)
                batched = BatchBeamSearch(
                    scorer, max_active_requests=wave, micro_batch_size=micro
                ).run_all(requests)
                assert_results_equal(self, reference, batched)

    def test_scores_and_text_are_aligned_and_sorted(self) -> None:
        requests = [
            Request(request_id="a", prompt=(1, 2), beam_width=4, max_new_tokens=6),
            Request(request_id="b", prompt=(3,), beam_width=5, max_new_tokens=4, eos_token_id=2),
        ]
        results = BatchBeamSearch(ToyLanguageModelScorer(VOCAB)).run_all(requests)
        for result in results.values():
            self.assertEqual(len(result.sequences), len(result.scores))
            self.assertEqual(
                list(result.scores), sorted(result.scores, reverse=True)
            )
            for sequence, score in zip(result.sequences, result.scores):
                paired = [
                    s for seq, s in zip(result.sequences, result.scores)
                    if seq == sequence
                ]
                self.assertIn(score, paired)

    def test_zero_new_tokens_returns_prompt(self) -> None:
        request = Request(request_id=0, prompt=(4, 5, 6), beam_width=3, max_new_tokens=0)
        baseline = BaselineBeamSearch(ToyLanguageModelScorer(VOCAB)).search(request)
        batched = BatchBeamSearch(ToyLanguageModelScorer(VOCAB)).run_all([request])[0]
        self.assertEqual(baseline.sequences, ((4, 5, 6),))
        self.assertEqual(batched.sequences, baseline.sequences)
        self.assertEqual(batched.scores, (0.0,))

    def test_eos_halts_and_retains_finished_beams(self) -> None:
        requests = [
            Request(
                request_id=7, prompt=(1,), beam_width=3,
                max_new_tokens=12, eos_token_id=0,
            )
        ]
        baseline = BaselineBeamSearch(ToyLanguageModelScorer(VOCAB, seed=7)).run_all(requests)
        batched = BatchBeamSearch(ToyLanguageModelScorer(VOCAB, seed=7)).run_all(requests)
        assert_results_equal(self, baseline, batched)
        for result in batched.values():
            for sequence in result.sequences:
                self.assertLessEqual(len(sequence), 1 + 12)


if __name__ == "__main__":
    unittest.main()
