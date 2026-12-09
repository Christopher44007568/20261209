from __future__ import annotations

import unittest

from graphql_incremental import (
    HeaderTooLarge,
    InvalidBoundary,
    MultipartDecoder,
    PartTooLarge,
    TruncatedMultipart,
    boundary_from_content_type,
)
from tests.wire import encode_multipart, split_every


class ContentTypeTests(unittest.TestCase):
    def test_quoted_and_unquoted_boundaries(self) -> None:
        self.assertEqual(
            boundary_from_content_type(
                'multipart/mixed; boundary="abc"; deferSpec=20220824'
            ),
            b"abc",
        )
        self.assertEqual(
            boundary_from_content_type("multipart/mixed; boundary=xyz"),
            b"xyz",
        )

    def test_requires_multipart_boundary(self) -> None:
        from graphql_incremental import MissingBoundary

        with self.assertRaises(MissingBoundary):
            boundary_from_content_type("application/json")
        with self.assertRaises(MissingBoundary):
            boundary_from_content_type("multipart/mixed")


class MultipartTests(unittest.TestCase):
    def wire(self, **kwargs) -> bytes:
        return encode_multipart(
            [
                {"data": {"a": 1}, "hasNext": True},
                {"incremental": [{"path": ["a"], "data": {"b": 2}}], "hasNext": False},
            ],
            **kwargs,
        )

    def test_every_split_point(self) -> None:
        wire = self.wire()
        for size in range(1, len(wire) + 1):
            decoder = MultipartDecoder(boundary="graphql")
            parts = []
            for chunk in split_every(wire, size):
                parts.extend(decoder.feed(chunk))
            parts.extend(decoder.finish())
            self.assertEqual(len(parts), 2, size)
            self.assertEqual(parts[0].body, b'{"data":{"a":1},"hasNext":true}')
            self.assertEqual(
                parts[1].body,
                b'{"incremental":[{"path":["a"],"data":{"b":2}}],"hasNext":false}',
            )
            self.assertEqual(decoder.pending_bytes, 0)

    def test_lf_only_and_preamble(self) -> None:
        wire = self.wire(lf_only=True, preamble=b"ignored preamble\n")
        decoder = MultipartDecoder(boundary="graphql")
        parts = []
        for chunk in split_every(wire, 3):
            parts.extend(decoder.feed(chunk))
        parts.extend(decoder.finish())
        self.assertEqual(len(parts), 2)
        self.assertEqual(parts[0].headers["content-type"], "application/json")

    def test_boundary_lookalike_inside_body_is_not_a_delimiter(self) -> None:
        wire = (
            b"--graphql\r\n\r\n"
            b"abc\r\n--graphql-not-a-boundary\r\n"
            b"--graphql--\r\n"
        )
        decoder = MultipartDecoder(boundary="graphql")
        self.assertEqual(
            decoder.feed(wire)[0].body,
            b"abc\r\n--graphql-not-a-boundary",
        )
        decoder.finish()

    def test_truncated_and_sticky_error(self) -> None:
        decoder = MultipartDecoder(boundary="graphql")
        decoder.feed(b"--graphql\r\n\r\n{}")
        with self.assertRaises(TruncatedMultipart):
            decoder.finish()
        with self.assertRaises(Exception):
            decoder.feed(b"")

    def test_limits(self) -> None:
        with self.assertRaises(HeaderTooLarge):
            MultipartDecoder(
                boundary="graphql", max_header_bytes=8
            ).feed(b"--graphql\r\nX-Long: value")
        decoder = MultipartDecoder(boundary="graphql", max_part_bytes=3)
        with self.assertRaises(PartTooLarge):
            decoder.feed(b"--graphql\r\n\r\nabcd")

    def test_invalid_prefix_boundary(self) -> None:
        with self.assertRaises(InvalidBoundary):
            MultipartDecoder(boundary="--")


if __name__ == "__main__":
    unittest.main()
