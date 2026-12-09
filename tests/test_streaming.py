from __future__ import annotations

import io
import unittest

from ndjson_reader import (
    NDJSONDecodeError,
    NDJSONError,
    NDJSONLineTooLongError,
    NDJSONParseError,
    NDJSONReader,
    NDJSONStateError,
)


def collect(chunks, **kwargs):
    reader = NDJSONReader(**kwargs)
    return list(reader.iter_chunks(chunks))


def read_in_byte_chunks(payload, **kwargs):
    chunks = (payload[index : index + 1] for index in range(len(payload)))
    return collect(chunks, **kwargs)


class StreamingTests(unittest.TestCase):
    def test_records_are_ordered_and_final_line_is_flushed(self):
        payload = b'{"id":0}\n{"id":1}\n{"id":2}'
        reader = NDJSONReader()
        self.assertEqual(reader.feed(payload[:11]), [{"id": 0}])
        self.assertEqual(reader.feed(payload[11:]), [{"id": 1}])
        self.assertEqual(reader.finish(), [{"id": 2}])
        self.assertTrue(reader.finished)
        self.assertEqual(reader.records_emitted, 3)

    def test_every_byte_split_preserves_utf8_and_order(self):
        payload = (
            '{"text":"中文😀"}\n'
            '{"text":"café"}\n'
            '{"text":"𝄞"}'
        ).encode("utf-8")
        expected = [
            {"text": "中文😀"},
            {"text": "café"},
            {"text": "𝄞"},
        ]
        self.assertEqual(read_in_byte_chunks(payload), expected)
        for split in range(len(payload) + 1):
            self.assertEqual(
                collect([payload[:split], payload[split:]]),
                expected,
            )

    def test_every_byte_split_does_not_reorder_many_records(self):
        payload = b"".join(
            ('{"id":%d}\n' % index).encode() for index in range(1000)
        )
        expected = [{"id": index} for index in range(1000)]
        self.assertEqual(read_in_byte_chunks(payload), expected)

    def test_long_single_line_across_many_chunks(self):
        body = "x" * (8 * 1024 * 1024)
        payload = ('{"data":"%s"}' % body).encode()
        chunks = (
            payload[index : index + 4093]
            for index in range(0, len(payload), 4093)
        )
        records = collect(chunks)
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["data"], body)

    def test_crlf_and_bom_are_supported(self):
        payload = b'\xef\xbb\xbf{"a":1}\r\n{"b":2}\r\n'
        self.assertEqual(read_in_byte_chunks(payload, allow_bom=True), [
            {"a": 1},
            {"b": 2},
        ])

    def test_read_from_binary_stream_with_no_trailing_newline(self):
        payload = b'{"a":"\xf0\x9f\x98\x80"}\n{"b":2}'
        records = list(NDJSONReader().read(io.BytesIO(payload), chunk_size=1))
        self.assertEqual(records, [{"a": "😀"}, {"b": 2}])

    def test_bytes_like_inputs(self):
        self.assertEqual(collect([bytearray(b'{"a":1}\n')]), [{"a": 1}])
        self.assertEqual(collect([memoryview(b'{"a":1}\n')]), [{"a": 1}])
        with self.assertRaises(TypeError):
            collect(['{"a":1}\n'])

    def test_empty_stream_has_no_records(self):
        reader = NDJSONReader()
        self.assertEqual(reader.finish(), [])
        self.assertTrue(reader.finished)

    def test_feed_after_finish_is_rejected(self):
        reader = NDJSONReader()
        reader.finish()
        with self.assertRaises(NDJSONStateError):
            reader.feed(b"{}")


class ErrorLocationTests(unittest.TestCase):
    def assert_same_error(self, payload, split_points, error_type, expected):
        errors = []
        for split in split_points:
            chunks = [payload[:split]]
            rest = payload[split:]
            chunks.extend(rest[index : index + 1] for index in range(len(rest)))
            reader = NDJSONReader()
            try:
                list(reader.iter_chunks(chunks))
            except error_type as exc:
                errors.append(
                    (
                        exc.line_number,
                        exc.record_number,
                        exc.byte_offset,
                        exc.column,
                    )
                )
            except NDJSONError as exc:
                self.fail(f"unexpected error type: {type(exc).__name__}")
        self.assertEqual(errors, [expected] * len(split_points))

    def test_json_error_position_is_split_invariant(self):
        payload = '{"id":1}\n{"文本":"ok"}\n{"坏":?}\n'.encode()
        bad_offset = payload.index(b"?")
        expected = (3, 3, bad_offset, 6)
        self.assert_same_error(
            payload, range(len(payload) + 1), NDJSONParseError, expected
        )

    def test_utf8_error_position_is_split_invariant(self):
        payload = b'{"id":1}\n{"x":"\xff"}\n'
        bad_offset = payload.index(b"\xff")
        expected = (2, 2, bad_offset, 7)
        self.assert_same_error(
            payload, range(len(payload) + 1), NDJSONDecodeError, expected
        )

    def test_utf8_error_column_counts_characters(self):
        payload = '{"é":1}\n{"é":'.encode("utf-8") + b"\xff}"
        reader = NDJSONReader()
        try:
            list(reader.iter_chunks([payload]))
        except NDJSONDecodeError as exc:
            self.assertEqual(exc.line_number, 2)
            self.assertEqual(exc.record_number, 2)
            self.assertEqual(exc.byte_offset, payload.index(b"\xff"))
            self.assertEqual(exc.column, 6)
        else:
            self.fail("expected NDJSONDecodeError")

    def test_incomplete_final_utf8_sequence_is_reported_on_finish(self):
        reader = NDJSONReader()
        reader.feed(b'{"x":"\xf0\x9f')
        with self.assertRaises(NDJSONDecodeError) as caught:
            reader.finish()
        exc = caught.exception
        self.assertEqual(exc.line_number, 1)
        self.assertEqual(exc.record_number, 1)
        self.assertEqual(exc.byte_offset, 6)
        self.assertTrue(reader.failed)

    def test_json_column_is_character_based_and_byte_offset_is_exact(self):
        payload = '{"é":?}\n'.encode()
        bad_offset = payload.index(b"?")
        reader = NDJSONReader()
        with self.assertRaises(NDJSONParseError) as caught:
            list(reader.iter_chunks([payload]))
        exc = caught.exception
        self.assertEqual(exc.line_number, 1)
        self.assertEqual(exc.record_number, 1)
        self.assertEqual(exc.byte_offset, bad_offset)
        self.assertEqual(exc.column, 6)

    def test_error_positions_from_a_later_feed(self):
        reader = NDJSONReader()
        self.assertEqual(reader.feed(b'{"ok":1}\n'), [{"ok": 1}])
        with self.assertRaises(NDJSONParseError) as caught:
            reader.feed(b'{"bad":?}\n')
        exc = caught.exception
        self.assertEqual(exc.line_number, 2)
        self.assertEqual(exc.record_number, 2)
        self.assertEqual(exc.byte_offset, 16)
        self.assertEqual(exc.column, 8)
        with self.assertRaises(NDJSONStateError):
            reader.feed(b"{}\n")


class ParsingBehaviorTests(unittest.TestCase):
    def test_blank_lines_are_strict_by_default(self):
        with self.assertRaises(NDJSONParseError) as caught:
            collect([b'\n{"a":1}\n'])
        self.assertEqual(caught.exception.line_number, 1)
        self.assertEqual(caught.exception.byte_offset, 0)

    def test_blank_lines_can_be_skipped(self):
        records = collect(
            [b'\n  \n{"a":1}\n\r\n{"b":2}'],
            skip_blank_lines=True,
        )
        self.assertEqual(records, [{"a": 1}, {"b": 2}])

    def test_raw_lines_mode(self):
        records = collect(
            ['{"a":1}\n{"b":2}'.encode()],
            parse_json=False,
        )
        self.assertEqual(records, ['{"a":1}', '{"b":2}'])

    def test_non_finite_constants_are_rejected(self):
        with self.assertRaises(NDJSONParseError) as caught:
            collect([b'{"x":1}\n{"x":NaN}\n'])
        exc = caught.exception
        self.assertEqual(exc.line_number, 2)
        self.assertEqual(exc.byte_offset, 13)
        self.assertEqual(exc.column, 6)

    def test_max_line_bytes_is_enforced_for_direct_and_split_lines(self):
        expected = (1, 1, 5, None)
        for chunks in ([b"123456\n"], [b"123", b"456\n"]):
            with self.assertRaises(NDJSONLineTooLongError) as caught:
                collect(chunks, max_line_bytes=5)
            exc = caught.exception
            self.assertEqual(
                (exc.line_number, exc.record_number, exc.byte_offset, exc.column),
                expected,
            )


if __name__ == "__main__":
    unittest.main()
