from __future__ import annotations

import json
import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from weightedstats import (  # noqa: E402
    WeightedStats,
    WeightedSummary,
    relative_error,
)
from tests.test_core import make_records, reference


def chunk_records(
    records: list[tuple[float, float]], chunk_size: int
) -> list[list[tuple[float, float]]]:
    return [records[i : i + chunk_size] for i in range(0, len(records), chunk_size)]


class SummaryMergeTests(unittest.TestCase):
    def test_chunked_merge_matches_monolithic(self) -> None:
        records = make_records(3000, seed=4242)
        chunks = chunk_records(records, 211)
        summaries = [
            WeightedSummary.from_records(chunk, chunk_id=f"chunk-{index}")
            for index, chunk in enumerate(chunks)
        ]
        merged = WeightedSummary.merge_summaries(summaries)
        expected = reference(records)
        self.assertLess(relative_error(merged.mean, expected["mean"]), 1e-12)
        self.assertLess(relative_error(merged.variance, expected["variance"]), 1e-12)
        self.assertLess(
            relative_error(merged.total_weight, expected["total_weight"]), 1e-12
        )
        self.assertEqual(merged.minimum, expected["minimum"])
        self.assertEqual(merged.maximum, expected["maximum"])
        self.assertEqual(merged.observation_count, len(records))

    def test_duplicate_chunk_ids_counted_once(self) -> None:
        records = make_records(500, seed=99)
        chunks = chunk_records(records, 63)
        summaries = [
            WeightedSummary.from_records(chunk, chunk_id=index)
            for index, chunk in enumerate(chunks)
        ]
        merged = WeightedSummary.merge_summaries(summaries + summaries)
        expected = reference(records)
        self.assertEqual(merged.observation_count, len(records))
        self.assertEqual(len(merged.merged_chunk_ids), len(summaries))
        self.assertLess(relative_error(merged.mean, expected["mean"]), 1e-12)

        builder = WeightedStats()
        first_pass = builder.merge_many(summaries)
        second_pass = builder.merge_many(summaries)
        self.assertEqual(first_pass, len(summaries))
        self.assertEqual(second_pass, 0)
        self.assertEqual(builder.observation_count, len(records))
        self.assertLess(relative_error(builder.mean, expected["mean"]), 1e-12)

    def test_json_roundtrip_preserves_statistics(self) -> None:
        records = make_records(777, seed=7)
        summary = WeightedSummary.from_records(records, chunk_id="json")
        payload = json.loads(json.dumps(summary.to_dict()))
        restored = WeightedSummary.from_dict(payload)
        self.assertEqual(restored.to_dict(), summary.to_dict())
        self.assertEqual(restored.chunk_id, "json")

        records_b = make_records(640, seed=8)
        other = WeightedSummary.from_records(records_b, chunk_id="other")
        merged = WeightedSummary.merge_summaries([summary, other])
        restored_merged = WeightedSummary.merge_summaries(
            [WeightedSummary.from_dict(json.loads(json.dumps(summary.to_dict()))), other]
        )
        self.assertEqual(merged.to_dict(), restored_merged.to_dict())

    def test_merge_associative_and_order_independent(self) -> None:
        records = make_records(1200, seed=123)
        chunks = chunk_records(records, 97)
        summaries = [
            WeightedSummary.from_records(chunk, chunk_id=index)
            for index, chunk in enumerate(chunks)
        ]
        straight = WeightedSummary.merge_summaries(summaries)
        shuffled = list(summaries)
        random.Random(5).shuffle(shuffled)
        reordered = WeightedSummary.merge_summaries(shuffled)
        self.assertAlmostEqual(straight.mean, reordered.mean, places=12)
        self.assertAlmostEqual(straight.variance, reordered.variance, places=9)
        self.assertAlmostEqual(straight.total_weight, reordered.total_weight, places=9)

        half = len(summaries) // 2
        left = WeightedSummary.merge_summaries(summaries[:half])
        right = WeightedSummary.merge_summaries(summaries[half:])
        nested = WeightedSummary.merge_summaries([left, right])
        self.assertAlmostEqual(nested.mean, straight.mean, places=12)
        self.assertAlmostEqual(nested.variance, straight.variance, places=9)
        self.assertAlmostEqual(nested.total_weight, straight.total_weight, places=9)

    def test_empty_and_zero_weight_chunks(self) -> None:
        empty = WeightedSummary()
        zero_chunk = WeightedSummary.from_records(
            [(1.0, 0.0), (2.0, 0.0)], chunk_id="zeros"
        )
        live_chunk = WeightedSummary.from_records([(4.0, 1.0), (8.0, 3.0)], chunk_id="live")
        merged = WeightedSummary.merge_summaries([empty, zero_chunk, live_chunk])
        self.assertEqual(merged.mean, 7.0)
        self.assertEqual(merged.total_weight, 4.0)
        self.assertEqual(merged.zero_weight_count, 2)
        self.assertEqual(merged.observation_count, 4)

    def test_empty_summary_json_roundtrip(self) -> None:
        empty = WeightedSummary()
        restored = WeightedSummary.from_dict(json.loads(json.dumps(empty.to_dict())))
        self.assertIsNone(restored.mean)
        self.assertIsNone(restored.variance)
        self.assertEqual(restored.total_weight, 0.0)
        self.assertEqual(restored.to_dict(), empty.to_dict())

    def test_mapping_records_and_snapshots(self) -> None:
        stats = WeightedStats()
        applied = stats.update_many(
            [
                {"value": 1.0, "weight": 2.0, "update_id": "a"},
                {"value": 3.0, "weight": 4.0, "update_id": "b"},
                (5.0, 6.0, "c"),
                (7.0, 8.0),
            ]
        )
        self.assertEqual(applied, 4)
        self.assertEqual(stats.observation_count, 4)
        snapshot = stats.snapshot(chunk_id="snap")
        self.assertEqual(snapshot.mean, stats.mean)
        self.assertEqual(snapshot.variance, stats.variance)


if __name__ == "__main__":
    unittest.main()
