from __future__ import annotations

import unittest

from graphql_incremental import (
    IncompleteResponse,
    IncrementalParser,
    InvalidPayloadShape,
    MissingIncrementalPatch,
    StateError,
    parse_multipart,
    parse_payloads,
)
from tests.wire import encode_multipart


def initial(**extra):
    payload = {"data": extra.pop("data", {})}
    payload.update(extra)
    return payload


class LegacyFormatTests(unittest.TestCase):
    def test_defer_and_stream_match_complete_response(self) -> None:
        parser = IncrementalParser(keep_patch_history=True)
        parser.feed_payload(
            {
                "data": {
                    "person": {
                        "name": "Luke",
                        "films": [{"title": "A New Hope"}],
                    }
                },
                "hasNext": True,
            }
        )
        parser.feed_payload(
            {
                "incremental": [
                    {
                        "path": ["person"],
                        "label": "homeworld",
                        "data": {"homeworld": {"name": "Tatooine"}},
                    }
                ],
                "hasNext": True,
            }
        )
        parser.feed_payload(
            {
                "incremental": [
                    {
                        "path": ["person", "films"],
                        "label": "films",
                        "items": [{"title": "The Empire Strikes Back"}],
                    }
                ],
                "hasNext": False,
            }
        )
        result = parser.finish()
        expected = {
            "person": {
                "name": "Luke",
                "films": [
                    {"title": "A New Hope"},
                    {"title": "The Empire Strikes Back"},
                ],
                "homeworld": {"name": "Tatooine"},
            }
        }
        self.assertEqual(result.data, expected)
        self.assertEqual(
            result.labels,
            {
                "homeworld": (("person",),),
                "films": (("person", "films"),),
            },
        )
        self.assertEqual([record.path for record in result.patches], [
            ("person",),
            ("person", "films"),
        ])
        self.assertTrue(result.complete)

    def test_duplicate_defer_patch_is_idempotent(self) -> None:
        parser = IncrementalParser()
        parser.feed_payload({"data": {"u": {}}, "hasNext": True})
        patch = {
            "incremental": [
                {"path": ["u"], "label": "details", "data": {"name": "A"}}
            ],
            "hasNext": True,
        }
        parser.feed_payload(patch)
        parser.feed_payload(patch)
        parser.feed_payload({"hasNext": False})
        result = parser.finish()
        self.assertEqual(result.data, {"u": {"name": "A"}})
        self.assertEqual(parser.duplicate_count, 1)

    def test_duplicate_label_with_different_data_does_not_replace_result(self) -> None:
        parser = IncrementalParser()
        parser.feed_payload({"data": {"u": {"name": "original"}}, "hasNext": True})
        parser.feed_payload(
            {
                "incremental": [
                    {"path": ["u"], "label": "same", "data": {"name": "new"}}
                ],
                "hasNext": True,
            }
        )
        parser.feed_payload(
            {
                "incremental": [
                    {"path": ["u"], "label": "same", "data": {"name": "stale"}}
                ],
                "hasNext": False,
            }
        )
        self.assertEqual(parser.finish().data, {"u": {"name": "new"}})

    def test_same_stream_label_can_deliver_multiple_distinct_chunks(self) -> None:
        parser = IncrementalParser()
        parser.feed_payload({"data": {"items": []}, "hasNext": True})
        parser.feed_payload(
            {
                "incremental": [
                    {"path": ["items"], "label": "s", "items": [1]}
                ],
                "hasNext": True,
            }
        )
        parser.feed_payload(
            {
                "incremental": [
                    {"path": ["items"], "label": "s", "items": [2]}
                ],
                "hasNext": False,
            }
        )
        self.assertEqual(parser.finish().data, {"items": [1, 2]})

    def test_duplicate_stream_chunk_is_not_appended_twice(self) -> None:
        parser = IncrementalParser()
        parser.feed_payload({"data": {"items": []}, "hasNext": True})
        patch = {
            "incremental": [
                {"path": ["items"], "label": "s", "items": [{"id": 1}]}
            ],
            "hasNext": True,
        }
        parser.feed_payload(patch)
        parser.feed_payload(patch)
        parser.feed_payload({"hasNext": False})
        self.assertEqual(parser.finish().data, {"items": [{"id": 1}]})

    def test_expected_patch_missing_blocks_completion(self) -> None:
        parser = IncrementalParser(
            expected_patches=[("details", ("u",))],
        )
        parser.feed_payload({"data": {"u": {}}, "hasNext": True})
        parser.feed_payload({"hasNext": False})
        self.assertFalse(parser.complete)
        with self.assertRaises(MissingIncrementalPatch):
            parser.finish()


class V02FormatTests(unittest.TestCase):
    def test_pending_out_of_order_completion(self) -> None:
        parser = IncrementalParser(keep_patch_history=True)
        parser.feed_payload(
            {
                "data": {"person": {"name": "Luke", "films": ["A"]}},
                "pending": [
                    {"id": 0, "path": ["person"], "label": "homeworld"},
                    {"id": 1, "path": ["person", "films"], "label": "films"},
                ],
                "hasNext": True,
            }
        )
        parser.feed_payload(
            {
                "completed": [{"id": 1}, {"id": 0}],
                "hasNext": False,
            }
        )
        parser.feed_payload(
            {
                "incremental": [
                    {"id": 1, "items": ["B"]},
                    {"id": 0, "data": {"homeworld": "Tatooine"}},
                ],
                "hasNext": True,
            }
        )
        result = parser.finish()
        self.assertEqual(
            result.data,
            {
                "person": {
                    "name": "Luke",
                    "films": ["A", "B"],
                    "homeworld": "Tatooine",
                }
            },
        )
        self.assertTrue(result.complete)

    def test_newer_pending_result_wins_when_older_arrives_late(self) -> None:
        parser = IncrementalParser()
        parser.feed_payload(
            {
                "data": {"u": {}},
                "pending": [
                    {"id": 0, "path": ["u"], "label": "old"},
                    {"id": 1, "path": ["u"], "label": "new"},
                ],
                "hasNext": True,
            }
        )
        parser.feed_payload(
            {
                "incremental": [
                    {"id": 1, "data": {"name": "new"}},
                    {"id": 0, "data": {"name": "old"}},
                ],
                "completed": [{"id": 0}, {"id": 1}],
                "hasNext": False,
            }
        )
        self.assertEqual(parser.finish().data, {"u": {"name": "new"}})

    def test_missing_pending_patch_never_reports_complete(self) -> None:
        parser = IncrementalParser()
        parser.feed_payload(
            {
                "data": {"u": {}},
                "pending": [
                    {"id": 0, "path": ["u"], "label": "a"},
                    {"id": 1, "path": ["u"], "label": "b"},
                ],
                "hasNext": True,
            }
        )
        parser.feed_payload(
            {
                "incremental": [{"id": 0, "data": {"a": 1}}],
                "completed": [{"id": 0}, {"id": 1}],
                "hasNext": False,
            }
        )
        self.assertFalse(parser.complete)
        with self.assertRaises(MissingIncrementalPatch):
            parser.finish()

    def test_failed_patch_does_not_fail_other_patches(self) -> None:
        parser = IncrementalParser()
        parser.feed_payload(
            {
                "data": {"a": {"value": "initial"}, "b": {}},
                "pending": [
                    {"id": 0, "path": ["a"], "label": "a"},
                    {"id": 1, "path": ["b"], "label": "b"},
                ],
                "hasNext": True,
            }
        )
        parser.feed_payload(
            {
                "incremental": [
                    {"id": 1, "data": {"value": "success"}},
                ],
                "completed": [
                    {
                        "id": 0,
                        "errors": [{"message": "failed", "path": ["a"]}],
                    },
                    {"id": 1},
                ],
                "hasNext": False,
            }
        )
        result = parser.finish()
        self.assertEqual(
            result.data,
            {"a": {"value": "initial"}, "b": {"value": "success"}},
        )
        self.assertEqual(result.errors[0]["message"], "failed")
        self.assertTrue(result.complete)

    def test_completed_entry_with_data_and_errors_records_error_once(self) -> None:
        parser = IncrementalParser(keep_patch_history=True)
        parser.feed_payload(
            {
                "data": {"u": {}},
                "pending": [{"id": 0, "path": ["u"], "label": "u"}],
                "hasNext": True,
            }
        )
        parser.feed_payload(
            {
                "completed": [
                    {
                        "id": 0,
                        "data": {"name": "partial"},
                        "errors": [{"message": "field warning"}],
                    }
                ],
                "hasNext": False,
            }
        )
        result = parser.finish()
        self.assertEqual(result.data, {"u": {"name": "partial"}})
        self.assertEqual(len(result.errors), 1)
        self.assertEqual(result.patches[0].status, "failed")
        self.assertEqual(result.paths, (("u",),))

    def test_duplicate_completed_record_does_not_duplicate_errors(self) -> None:
        parser = IncrementalParser()
        parser.feed_payload(
            {
                "data": {"u": {}},
                "pending": [{"id": 0, "path": ["u"], "label": "u"}],
                "hasNext": True,
            }
        )
        completed = {"id": 0, "errors": [{"message": "failed"}]}
        parser.feed_payload({"completed": [completed], "hasNext": True})
        parser.feed_payload({"completed": [completed], "hasNext": False})
        result = parser.finish()
        self.assertEqual(len(result.errors), 1)
        self.assertTrue(result.complete)


class PathAndStateTests(unittest.TestCase):
    def test_path_creates_list_elements_and_nested_objects(self) -> None:
        parser = IncrementalParser()
        parser.feed_payload({"data": {"users": []}, "hasNext": True})
        parser.feed_payload(
            {
                "incremental": [
                    {
                        "path": ["users", 2],
                        "label": "user3",
                        "data": {"name": "third"},
                    }
                ],
                "hasNext": False,
            }
        )
        self.assertEqual(
            parser.finish().data,
            {"users": [None, None, {"name": "third"}]},
        )

    def test_paths_include_patches_without_labels(self) -> None:
        parser = IncrementalParser()
        parser.feed_payload({"data": {"u": {}}, "hasNext": True})
        parser.feed_payload(
            {
                "incremental": [{"path": ["u"], "data": {"x": 1}}],
                "hasNext": False,
            }
        )
        self.assertEqual(parser.finish().paths, (("u",),))

    def test_root_defer_and_extension_merge(self) -> None:
        parser = IncrementalParser()
        parser.feed_payload(
            {
                "data": {"a": 1},
                "extensions": {"trace": {"one": 1}},
                "hasNext": True,
            }
        )
        parser.feed_payload(
            {
                "incremental": [{"path": [], "label": "root", "data": {"b": 2}}],
                "extensions": {"trace": {"two": 2}},
                "hasNext": False,
            }
        )
        result = parser.finish()
        self.assertEqual(result.data, {"a": 1, "b": 2})
        self.assertEqual(
            result.extensions,
            {"trace": {"one": 1, "two": 2}},
        )

    def test_single_payload_without_has_next_is_complete(self) -> None:
        result = parse_payloads([{"data": {"x": 1}}])
        self.assertTrue(result.complete)
        self.assertEqual(result.data, {"x": 1})

    def test_snapshot_is_incomplete_until_all_patches_arrive(self) -> None:
        parser = IncrementalParser()
        parser.feed_payload(
            {
                "data": {"a": {}},
                "pending": [{"id": 0, "path": ["a"], "label": "a"}],
                "hasNext": True,
            }
        )
        self.assertFalse(parser.snapshot().complete)
        parser.feed_payload({"hasNext": False})
        self.assertFalse(parser.snapshot().complete)

    def test_feed_after_finish_is_rejected(self) -> None:
        parser = IncrementalParser()
        parser.feed_payload({"data": {}})
        parser.finish()
        with self.assertRaises(StateError):
            parser.feed_payload({"data": {}})
        other = IncrementalParser()
        with self.assertRaises(InvalidPayloadShape):
            other.feed_payload({"pending": [{"path": []}]})

    def test_invalid_shapes_are_rejected(self) -> None:
        parser = IncrementalParser()
        with self.assertRaises(InvalidPayloadShape):
            parser.feed_payload({"incremental": {}})
        with self.assertRaises(StateError):
            parser.feed_payload({"data": {}})


class EndToEndMultipartTests(unittest.TestCase):
    def test_raw_multipart_matches_payload_result(self) -> None:
        payloads = [
            {
                "data": {"person": {"name": "Luke"}},
                "pending": [
                    {"id": 0, "path": ["person"], "label": "homeworld"}
                ],
                "hasNext": True,
            },
            {
                "incremental": [
                    {"id": 0, "data": {"homeworld": {"name": "Tatooine"}}}
                ],
                "completed": [{"id": 0}],
                "hasNext": False,
            },
        ]
        wire = encode_multipart(payloads)
        result = parse_multipart(
            [wire],
            content_type='multipart/mixed; boundary="graphql"; deferSpec=20220824',
        )
        self.assertEqual(
            result.data,
            {"person": {"name": "Luke", "homeworld": {"name": "Tatooine"}}},
        )
        self.assertTrue(result.complete)

    def test_byte_chunked_multipart_is_order_independent_of_cuts(self) -> None:
        payloads = [
            {"data": {"x": {"n": 1}}, "hasNext": True},
            {
                "incremental": [{"path": ["x"], "label": "d", "data": {"m": 2}}],
                "hasNext": True,
            },
            {
                "incremental": [{"path": ["x"], "label": "s", "items": [3]}],
                "hasNext": False,
            },
        ]
        wire = encode_multipart(payloads)
        reference = parse_multipart([wire], boundary="graphql")
        for size in (1, 2, 5, 11, 64):
            chunks = [
                wire[index : index + size]
                for index in range(0, len(wire), size)
            ]
            result = parse_multipart(chunks, boundary="graphql")
            self.assertEqual(result.data, reference.data)
            self.assertEqual(result.labels, reference.labels)

    def test_complete_waits_for_closing_multipart_boundary(self) -> None:
        wire = encode_multipart(
            [{"data": {"x": 1}, "hasNext": False}]
        )
        cut = wire.rfind(b"--graphql--")
        parser = IncrementalParser(boundary="graphql")
        parser.feed(wire[:cut])
        self.assertFalse(parser.complete)
        parser.feed(wire[cut:])
        self.assertTrue(parser.complete)
        self.assertTrue(parser.finish().complete)


if __name__ == "__main__":
    unittest.main()
