import unittest

from cmstream import MarkdownParser, ParserOptions, ParseError, parse_document


def parse_strict(data, chunk_size):
    parser = MarkdownParser(ParserOptions(strict=True), build_ast=False)
    for start in range(0, len(data), chunk_size):
        parser.feed_into(data[start : start + chunk_size], lambda event: None)
    parser.finish_into(lambda event: None)


class ErrorPositionTests(unittest.TestCase):
    def test_unclosed_fence_position_is_chunk_independent(self):
        document = "ok\n\n```python\nvalue\n".encode()
        expected = None
        for size in (1, 2, 3, 5, 9, len(document)):
            with self.assertRaises(ParseError) as caught:
                parse_strict(document, size)
            error = caught.exception
            current = (error.code, error.offset, error.line, error.column)
            expected = expected or current
            self.assertEqual(current, expected)
            self.assertEqual(error.code, "unclosed_fence")
            self.assertEqual(error.offset, 4)
            self.assertEqual(error.line, 3)
            self.assertEqual(error.column, 1)
            self.assertLessEqual(error.offset, len(document))

    def test_malformed_reference_position(self):
        document = "ok\n\n[bad]:\n".encode()
        expected = None
        for size in (1, 3, 7, len(document)):
            with self.assertRaises(ParseError) as caught:
                parse_strict(document, size)
            error = caught.exception
            current = (error.code, error.offset, error.line, error.column)
            expected = expected or current
            self.assertEqual(current, expected)
            self.assertEqual(error.code, "malformed_reference_definition")
            self.assertEqual(error.offset, 4)
            self.assertEqual(error.line, 3)
            self.assertLessEqual(error.offset, len(document))

    def test_deep_nesting_is_an_error_within_bounds(self):
        document = ("- " * 80) + "leaf\n"
        expected = None
        for size in (1, 5, 17, len(document)):
            with self.assertRaises(ParseError) as caught:
                parser = MarkdownParser(
                    ParserOptions(strict=True, max_depth=16), build_ast=False
                )
                data = document.encode()
                for start in range(0, len(data), size):
                    parser.feed_into(data[start : start + size], lambda event: None)
                parser.finish_into(lambda event: None)
            error = caught.exception
            current = (error.code, error.offset, error.line, error.column)
            expected = expected or current
            self.assertEqual(current, expected)
            self.assertEqual(error.code, "max_depth_exceeded")
            self.assertLessEqual(error.offset, len(data))

    def test_invalid_utf8_position(self):
        document = b"ok\n\xff\n"
        for size in (1, 2, 3, len(document)):
            with self.assertRaises(ParseError) as caught:
                parser = MarkdownParser(build_ast=False)
                for start in range(0, len(document), size):
                    parser.feed_into(document[start : start + size], lambda event: None)
                parser.finish_into(lambda event: None)
            error = caught.exception
            self.assertEqual(error.code, "invalid_utf8")
            self.assertEqual(error.offset, 3)
            self.assertLessEqual(error.offset, len(document))

    def test_non_strict_diagnostics_are_stable(self):
        document = "a\n\n[bad]:\n\n```\nx\n"
        expected = [item.to_dict() for item in parse_document(document).diagnostics]
        for size in (1, 2, 7, 64):
            diagnostics = [
                item.to_dict()
                for item in parse_document(document, chunk_size=size).diagnostics
            ]
            self.assertEqual(diagnostics, expected)

    def test_every_prefix_has_an_in_bounds_error_or_parse(self):
        document = "```\na\n```\n[x]: /u\n- a\n  - b\n"
        data = document.encode()
        for end in range(len(data) + 1):
            prefix = data[:end]
            try:
                parse_strict(prefix, 3)
            except ParseError as error:
                self.assertLessEqual(error.offset, len(prefix))
                self.assertGreaterEqual(error.offset, 0)


if __name__ == "__main__":
    unittest.main()
