import random
import threading
import unittest

from batch_merge import (
    BatchResultMerger,
    CancelOutcome,
    SubmitOutcome,
    UnknownRequestError,
)


class BatchResultMergerTests(unittest.TestCase):
    def test_out_of_order_results_return_in_original_order(self):
        ids = [f"req-{index}" for index in range(12)]
        merger = BatchResultMerger(ids)
        shuffled = list(ids)
        random.Random(7).shuffle(shuffled)

        for request_id in shuffled:
            self.assertEqual(
                merger.submit(request_id, f"value:{request_id}"),
                SubmitOutcome.ACCEPTED,
            )

        results = merger.take_ready()
        self.assertEqual([result.request_id for result in results], ids)
        self.assertEqual(
            [result.value for result in results],
            [f"value:{request_id}" for request_id in ids],
        )
        self.assertEqual([result.ordinal for result in results], list(range(len(ids))))
        self.assertEqual(merger.take_ready(), [])
        self.assertTrue(merger.is_drained)

    def test_duplicate_completion_keeps_first_value_and_emits_once(self):
        merger = BatchResultMerger(["a", "b"])
        self.assertEqual(merger.submit("b", "first-b"), SubmitOutcome.ACCEPTED)
        self.assertEqual(merger.submit("b", "second-b"), SubmitOutcome.DUPLICATE)
        self.assertEqual(merger.submit("a", "a"), SubmitOutcome.ACCEPTED)

        results = merger.take_ready()
        self.assertEqual([result.value for result in results], ["a", "first-b"])
        self.assertEqual(merger.submit("a", "late-a"), SubmitOutcome.DUPLICATE)
        self.assertEqual(merger.take_ready(), [])

        stats = merger.snapshot()
        self.assertEqual(stats.accepted, 2)
        self.assertEqual(stats.duplicate_submissions, 2)
        self.assertEqual(stats.emitted, 2)
        self.assertEqual(stats.buffered, 0)

    def test_cancel_before_completion_returns_no_answer(self):
        merger = BatchResultMerger(["a", "b"])
        self.assertEqual(merger.cancel("a"), CancelOutcome.CANCELLED)
        self.assertEqual(merger.cancel("a"), CancelOutcome.ALREADY_CANCELLED)
        self.assertEqual(merger.submit("a", "ignored"), SubmitOutcome.CANCELLED)
        self.assertEqual(merger.submit("b", "b"), SubmitOutcome.ACCEPTED)

        results = merger.take_ready()
        self.assertEqual([result.request_id for result in results], ["b"])
        self.assertEqual(results[0].ordinal, 1)
        self.assertTrue(merger.is_resolved)
        self.assertTrue(merger.is_drained)

    def test_cancel_buffered_completion_discards_the_value(self):
        merger = BatchResultMerger(["a", "b", "c"])
        self.assertEqual(merger.submit("a", "a"), SubmitOutcome.ACCEPTED)
        self.assertEqual(merger.submit("b", "b"), SubmitOutcome.ACCEPTED)
        self.assertEqual(merger.cancel("b"), CancelOutcome.CANCELLED)
        self.assertEqual(merger.submit("c", "c"), SubmitOutcome.ACCEPTED)

        results = merger.take_ready()
        self.assertEqual([result.request_id for result in results], ["a", "c"])
        self.assertEqual([result.ordinal for result in results], [0, 2])
        self.assertEqual(merger.snapshot().cancelled_after_completion, 1)

    def test_cancel_after_return_cannot_retract_or_duplicate(self):
        merger = BatchResultMerger(["a"])
        self.assertEqual(merger.submit("a", "a"), SubmitOutcome.ACCEPTED)
        self.assertEqual(len(merger.take_ready()), 1)
        self.assertEqual(merger.cancel("a"), CancelOutcome.ALREADY_RETURNED)
        self.assertEqual(merger.take_ready(), [])
        self.assertEqual(merger.submit("a", "again"), SubmitOutcome.DUPLICATE)

    def test_cancelled_hole_does_not_block_later_buffered_results(self):
        merger = BatchResultMerger(["a", "b", "c"])
        self.assertEqual(merger.submit("c", "c"), SubmitOutcome.ACCEPTED)
        self.assertEqual(merger.cancel("a"), CancelOutcome.CANCELLED)
        self.assertEqual(merger.submit("b", "b"), SubmitOutcome.ACCEPTED)

        results = merger.take_ready()
        self.assertEqual([result.request_id for result in results], ["b", "c"])
        self.assertEqual([result.ordinal for result in results], [1, 2])

    def test_unknown_ids_are_rejected(self):
        merger = BatchResultMerger(["a"])
        with self.assertRaises(UnknownRequestError):
            merger.submit("missing", "value")
        with self.assertRaises(UnknownRequestError):
            merger.cancel("missing")

    def test_duplicate_batch_ids_are_rejected(self):
        with self.assertRaises(ValueError):
            BatchResultMerger(["same", "same"])

    def test_empty_batch(self):
        merger = BatchResultMerger([])
        self.assertEqual(merger.take_ready(), [])
        self.assertTrue(merger.is_resolved)
        self.assertTrue(merger.is_drained)

    def test_all_cancelled_batch_is_drained_without_an_output(self):
        merger = BatchResultMerger(["a", "b"])
        merger.cancel("a")
        merger.cancel("b")
        self.assertTrue(merger.is_resolved)
        self.assertTrue(merger.is_drained)
        self.assertEqual(merger.take_ready(), [])

    def test_none_is_a_valid_completion_value(self):
        merger = BatchResultMerger(["a"])
        self.assertEqual(merger.submit("a", None), SubmitOutcome.ACCEPTED)
        results = merger.take_ready()
        self.assertEqual(len(results), 1)
        self.assertIsNone(results[0].value)


class RandomAndConcurrentTests(unittest.TestCase):
    def test_random_interleaving_has_zero_position_mismatches(self):
        ids = [f"req-{index}" for index in range(40)]

        for seed in range(25):
            rng = random.Random(seed)
            merger = BatchResultMerger(ids)
            cancelled = set(rng.sample(ids, 8))
            operations = []

            for request_id in rng.sample(ids, len(ids)):
                operations.append(("submit", request_id))
                if request_id in cancelled:
                    operations.append(("cancel", request_id))
                if rng.random() < 0.5:
                    operations.append(("take", None))
            rng.shuffle(operations)

            emitted = []
            for operation, request_id in operations:
                if operation == "submit":
                    merger.submit(request_id, f"value:{request_id}")
                elif operation == "cancel":
                    merger.cancel(request_id)
                else:
                    emitted.extend(merger.take_ready())

            emitted.extend(merger.take_ready())
            for result in emitted:
                self.assertEqual(ids[result.ordinal], result.request_id)
                self.assertEqual(result.value, f"value:{result.request_id}")
            self.assertEqual(
                len(emitted), len({result.request_id for result in emitted})
            )

    def test_concurrent_completions_duplicates_and_cancellations(self):
        ids = [f"req-{index}" for index in range(64)]
        cancelled = set(ids[::7])
        barrier = threading.Barrier(len(ids) + 1)
        merger = BatchResultMerger(ids)
        errors = []

        def complete(request_id):
            try:
                barrier.wait()
                merger.submit(request_id, f"value:{request_id}")
                merger.submit(request_id, f"duplicate:{request_id}")
                if request_id in cancelled:
                    merger.cancel(request_id)
            except Exception as error:  # pragma: no cover - reported below
                errors.append(error)

        threads = [
            threading.Thread(target=complete, args=(request_id,))
            for request_id in ids
        ]
        for thread in threads:
            thread.start()
        barrier.wait()
        for thread in threads:
            thread.join()

        self.assertEqual(errors, [])
        emitted = merger.take_ready()
        self.assertEqual([result.request_id for result in emitted], [
            request_id for request_id in ids if request_id not in cancelled
        ])
        for result in emitted:
            self.assertEqual(result.value, f"value:{result.request_id}")
            self.assertEqual(ids[result.ordinal], result.request_id)
        self.assertEqual(
            len(emitted), len({result.request_id for result in emitted})
        )
        self.assertTrue(merger.is_drained)
