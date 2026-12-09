"""Cancellation semantics: step-boundary, per-id, whole-batch and isolation."""

from __future__ import annotations

import threading
import time
import unittest

from batch_beam import (
    BaselineBeamSearch,
    BatchBeamSearch,
    CancelToken,
    Request,
    ToyLanguageModelScorer,
)


def build_requests() -> list[Request]:
    return [
        Request(
            request_id=index, prompt=(index % 5, 1), beam_width=3,
            max_new_tokens=8, eos_token_id=0,
        )
        for index in range(8)
    ]


class CancellationTests(unittest.TestCase):
    def test_pre_cancelled_ids_are_absent(self) -> None:
        requests = build_requests()
        token = CancelToken(cancelled_ids={2, 5})
        results = BatchBeamSearch(ToyLanguageModelScorer(10), max_active_requests=2).run_all(
            requests, should_cancel=token
        )
        self.assertNotIn(2, results)
        self.assertNotIn(5, results)
        self.assertEqual(set(results), {0, 1, 3, 4, 6, 7})

    def test_mid_run_cancel_removes_only_target(self) -> None:
        requests = build_requests()
        seen: list[object] = []

        def should_cancel(request_id: object) -> bool:
            seen.append(request_id)
            return request_id == 3

        results = BatchBeamSearch(ToyLanguageModelScorer(10), max_active_requests=1).run_all(
            requests, should_cancel=should_cancel
        )
        self.assertNotIn(3, results)
        survivors = [request for request in requests if request.request_id != 3]
        reference = BaselineBeamSearch(ToyLanguageModelScorer(10)).run_all(survivors)
        self.assertEqual(set(results), set(reference))
        for request_id, expected in reference.items():
            self.assertEqual(results[request_id].sequences, expected.sequences)
            self.assertEqual(results[request_id].scores, expected.scores)

    def test_cancel_token_whole_batch(self) -> None:
        token = CancelToken()
        token.cancel()
        results = BatchBeamSearch(ToyLanguageModelScorer(10)).run_all(
            build_requests(), should_cancel=token
        )
        self.assertEqual(results, {})

    def test_cancel_from_another_thread_stops_batch(self) -> None:
        token = CancelToken()
        scorer = ToyLanguageModelScorer(
            10, dispatch_cost=200_000, prefix_cost=100_000
        )
        executor = BatchBeamSearch(scorer, max_active_requests=1)
        holder: dict[str, object] = {}

        def worker() -> None:
            holder["results"] = executor.run_all(build_requests(), should_cancel=token)

        thread = threading.Thread(target=worker)
        thread.start()
        time.sleep(0.05)
        token.cancel(4)
        thread.join(timeout=5)
        self.assertFalse(thread.is_alive())
        self.assertNotIn(4, holder["results"])

    def test_cancelling_unknown_id_is_safe(self) -> None:
        token = CancelToken()
        token.cancel("not-in-batch")
        requests = build_requests()
        results = BatchBeamSearch(ToyLanguageModelScorer(10)).run_all(
            requests, should_cancel=token
        )
        self.assertEqual(set(results), {request.request_id for request in requests})

    def test_callable_check_and_token_equivalent(self) -> None:
        requests = build_requests()
        token = CancelToken(cancelled_ids={1})
        via_token = BatchBeamSearch(ToyLanguageModelScorer(10)).run_all(
            requests, should_cancel=token
        )
        via_callable = BatchBeamSearch(ToyLanguageModelScorer(10)).run_all(
            requests, should_cancel=lambda rid: rid == 1
        )
        self.assertEqual(set(via_token), set(via_callable))
        self.assertEqual(
            via_token[0].sequences, via_callable[0].sequences
        )


if __name__ == "__main__":
    unittest.main()
