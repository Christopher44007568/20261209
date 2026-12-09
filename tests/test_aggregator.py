from __future__ import annotations

import itertools
import threading
import time
import unittest

from ensemble_consistency import (
    CompletionStatus,
    ConsistencyStatus,
    EnsembleAggregator,
    SubmissionStatus,
    aggregate_payload,
)


LABELS = ("approve", "reject", "abstain-label")


def make_aggregator(threshold: float = 0.8) -> EnsembleAggregator:
    return EnsembleAggregator(
        ["member-c", "member-a", "member-b"],
        LABELS,
        consistency_threshold=threshold,
    )


def submit_set(
    aggregator: EnsembleAggregator,
    reports: list[tuple[str, int, dict[str, float] | None]],
) -> None:
    for member_id, version, probabilities in reports:
        aggregator.submit(member_id, version, probabilities, abstain=probabilities is None)


class DeterminismTests(unittest.TestCase):
    def test_out_of_order_and_duplicate_outputs_are_identical(self) -> None:
        reports = [
            ("member-a", 2, {"approve": 0.7, "reject": 0.2, "abstain-label": 0.1}),
            ("member-a", 1, {"approve": 0.4, "reject": 0.5, "abstain-label": 0.1}),
            ("member-b", 2, {"approve": 0.6, "reject": 0.3, "abstain-label": 0.1}),
            ("member-c", 1, {"approve": 0.5, "reject": 0.4, "abstain-label": 0.1}),
        ]
        outputs = []
        for permutation in itertools.permutations(reports):
            aggregator = make_aggregator()
            submit_set(aggregator, list(permutation))
            aggregator.submit(
                "member-a",
                2,
                reports[0][2],
            )
            outputs.append(aggregator.snapshot().to_dict())
        self.assertTrue(all(output == outputs[0] for output in outputs))

    def test_conflicting_same_version_uses_canonical_digest(self) -> None:
        first = {"approve": 0.9, "reject": 0.05, "abstain-label": 0.05}
        second = {"approve": 0.1, "reject": 0.8, "abstain-label": 0.1}
        results = []
        for reports in ([("member-a", 1, first), ("member-a", 1, second)],
                        [("member-a", 1, second), ("member-a", 1, first)]):
            aggregator = make_aggregator()
            submit_set(aggregator, reports)
            results.append(aggregator.snapshot().to_dict())
        self.assertEqual(results[0], results[1])
        self.assertEqual(aggregator.retained_report_count, 1)

    def test_conflicting_same_version_reports_are_stable(self) -> None:
        first = {"approve": 0.9, "reject": 0.05, "abstain-label": 0.05}
        second = {"approve": 0.1, "reject": 0.8, "abstain-label": 0.1}
        snapshots = []
        for reports in ([("member-a", 1, first), ("member-a", 1, second)],
                        [("member-a", 1, second), ("member-a", 1, first)]):
            aggregator = make_aggregator()
            submit_set(aggregator, reports)
            snapshots.append(aggregator.snapshot().to_dict())
        self.assertEqual(snapshots[0], snapshots[1])

    def test_repeated_exact_submissions_are_idempotent(self) -> None:
        aggregator = make_aggregator()
        probabilities = {"approve": 0.8, "reject": 0.15, "abstain-label": 0.05}
        first = aggregator.submit("member-a", 3, probabilities)
        second = aggregator.submit("member-a", 3, probabilities)
        self.assertIs(first.status, SubmissionStatus.ACCEPTED)
        self.assertIs(second.status, SubmissionStatus.DUPLICATE)
        self.assertEqual(aggregator.retained_report_count, 1)
        for _ in range(500):
            aggregator.submit("member-a", 3, probabilities)
        self.assertEqual(aggregator.retained_report_count, 1)

    def test_json_batch_output_is_independent_of_report_order(self) -> None:
        reports = [
            {
                "member_id": "member-a",
                "version": 2,
                "probabilities": {"approve": 0.7, "reject": 0.2, "abstain-label": 0.1},
            },
            {
                "member_id": "member-b",
                "version": 1,
                "probabilities": {"approve": 0.6, "reject": 0.3, "abstain-label": 0.1},
            },
        ]
        first = {
            "members": ["member-c", "member-b", "member-a"],
            "labels": list(reversed(LABELS)),
            "reports": reports,
        }
        second = {
            **first,
            "members": ["member-a", "member-b", "member-c"],
            "reports": list(reversed(reports)),
        }
        self.assertEqual(
            aggregate_payload(first).to_dict(),
            aggregate_payload(second).to_dict(),
        )


class VersionTests(unittest.TestCase):
    def test_old_version_cannot_overwrite_new_version(self) -> None:
        aggregator = make_aggregator()
        new = {"approve": 0.9, "reject": 0.08, "abstain-label": 0.02}
        old = {"approve": 0.2, "reject": 0.7, "abstain-label": 0.1}
        aggregator.submit("member-a", 5, new)
        outcome = aggregator.submit("member-a", 4, old)
        self.assertIs(outcome.status, SubmissionStatus.STALE)
        member = aggregator.snapshot().version_map
        self.assertEqual(member["member-a"], 5)

    def test_new_version_replaces_old_version(self) -> None:
        aggregator = make_aggregator()
        old = {"approve": 0.2, "reject": 0.7, "abstain-label": 0.1}
        new = {"approve": 0.9, "reject": 0.08, "abstain-label": 0.02}
        aggregator.submit("member-a", 1, old)
        outcome = aggregator.submit("member-a", 2, new)
        self.assertIs(outcome.status, SubmissionStatus.ACCEPTED)
        snapshot = aggregator.snapshot()
        self.assertEqual(snapshot.version_map["member-a"], 2)
        self.assertEqual(snapshot.members[0].probabilities, (0.02, 0.9, 0.08))

    def test_version_skew_is_explicit(self) -> None:
        aggregator = make_aggregator()
        aggregator.submit("member-a", 2, {label: 1 / 3 for label in LABELS})
        aggregator.submit("member-b", 1, {label: 1 / 3 for label in LABELS})
        snapshot = aggregator.snapshot()
        self.assertTrue(snapshot.version_skew)
        self.assertIs(snapshot.completion_status, CompletionStatus.PARTIAL)


class CompletionAndStatusTests(unittest.TestCase):
    def test_missing_member_is_partial_not_abstention(self) -> None:
        aggregator = make_aggregator()
        aggregator.submit(
            "member-a", 1, {"approve": 0.7, "reject": 0.2, "abstain-label": 0.1}
        )
        aggregator.submit("member-b", 1, abstain=True)
        snapshot = aggregator.snapshot()
        self.assertIs(snapshot.completion_status, CompletionStatus.PARTIAL)
        self.assertEqual(snapshot.missing_members, ("member-c",))
        self.assertEqual(snapshot.reported_count, 2)
        self.assertEqual(snapshot.abstained_count, 1)
        self.assertEqual(snapshot.participating_count, 1)
        self.assertIs(snapshot.consistency_status, ConsistencyStatus.INSUFFICIENT)
        self.assertIsNone(snapshot.consistency_score)

    def test_all_abstaining_members_are_complete_but_insufficient(self) -> None:
        aggregator = make_aggregator()
        for member_id in aggregator.active_members:
            aggregator.submit(member_id, 1, abstain=True)
        snapshot = aggregator.snapshot()
        self.assertIs(snapshot.completion_status, CompletionStatus.COMPLETE)
        self.assertIs(snapshot.consistency_status, ConsistencyStatus.INSUFFICIENT)
        self.assertEqual(snapshot.abstention_rate, 1.0)
        self.assertIsNone(snapshot.probabilities)

    def test_no_reports_is_empty(self) -> None:
        snapshot = make_aggregator().snapshot()
        self.assertIs(snapshot.completion_status, CompletionStatus.EMPTY)
        self.assertEqual(snapshot.missing_members, ("member-a", "member-b", "member-c"))
        self.assertIs(snapshot.consistency_status, ConsistencyStatus.INSUFFICIENT)

    def test_unanimous_and_divergent_scores(self) -> None:
        aggregator = make_aggregator()
        for member_id in ("member-a", "member-b"):
            aggregator.submit(
                member_id, 1, {"approve": 0.9, "reject": 0.05, "abstain-label": 0.05}
            )
        snapshot = aggregator.snapshot()
        self.assertIs(snapshot.consistency_status, ConsistencyStatus.UNANIMOUS)
        self.assertEqual(snapshot.consistency_score, 1.0)
        self.assertEqual(snapshot.mean_total_variation, 0.0)
        self.assertEqual(snapshot.normalized_js_divergence, 0.0)

        aggregator.submit(
            "member-b", 2, {"approve": 0.05, "reject": 0.9, "abstain-label": 0.05}
        )
        snapshot = aggregator.snapshot()
        self.assertIs(snapshot.consistency_status, ConsistencyStatus.DIVERGENT)
        self.assertLess(snapshot.consistency_score, 0.8)

    def test_partial_timeout_has_clear_status(self) -> None:
        aggregator = make_aggregator(threshold=0.8)
        aggregator.submit("member-a", 1, {"approve": 0.9, "reject": 0.05, "abstain-label": 0.05})
        started = time.monotonic()
        snapshot = aggregator.snapshot(wait_seconds=0.08)
        elapsed = time.monotonic() - started
        self.assertTrue(snapshot.deadline_exhausted)
        self.assertIs(snapshot.completion_status, CompletionStatus.PARTIAL)
        self.assertGreaterEqual(elapsed, 0.06)

    def test_partial_timeout_still_classifies_available_members(self) -> None:
        aggregator = make_aggregator(threshold=0.8)
        aggregator.submit(
            "member-a", 1, {"approve": 0.95, "reject": 0.03, "abstain-label": 0.02}
        )
        aggregator.submit(
            "member-b", 1, {"approve": 0.03, "reject": 0.95, "abstain-label": 0.02}
        )
        snapshot = aggregator.snapshot(wait_seconds=0.02)
        self.assertTrue(snapshot.deadline_exhausted)
        self.assertIs(snapshot.completion_status, CompletionStatus.PARTIAL)
        self.assertIs(snapshot.consistency_status, ConsistencyStatus.DIVERGENT)
        self.assertEqual(snapshot.participating_count, 2)
        self.assertEqual(snapshot.missing_members, ("member-c",))

    def test_waits_for_late_member_and_wakes_early(self) -> None:
        aggregator = make_aggregator()
        aggregator.submit("member-a", 1, {"approve": 0.9, "reject": 0.05, "abstain-label": 0.05})
        results = []

        def wait_for_snapshot() -> None:
            results.append(aggregator.snapshot(wait_seconds=0.5))

        thread = threading.Thread(target=wait_for_snapshot)
        thread.start()
        time.sleep(0.03)
        aggregator.submit("member-b", 1, {"approve": 0.8, "reject": 0.15, "abstain-label": 0.05})
        aggregator.submit("member-c", 1, {"approve": 0.85, "reject": 0.1, "abstain-label": 0.05})
        thread.join(timeout=1.0)
        self.assertFalse(thread.is_alive())
        self.assertEqual(len(results), 1)
        self.assertFalse(results[0].deadline_exhausted)
        self.assertIs(results[0].completion_status, CompletionStatus.COMPLETE)


if __name__ == "__main__":
    unittest.main()
