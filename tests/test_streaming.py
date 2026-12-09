import random
import unittest

from cmstream import (
    MarkdownParser,
    ParserOptions,
    parse_document,
    parse_events,
    event_digest,
)


SPECIAL_DOCUMENT = """\
# Overview

Text with *emphasis*, **strong**, `inline code`, and an [inline link](/a).
It also has a [forward reference][later] and [a shortcut].

[later]: /later "Later title"

- outer
  - middle
    - inner
      - deepest

```python
def f(x):
    return x < 3
```

""" + ("A very long paragraph line with ordinary prose. " * 500) + "\n"


def chunks(data, sizes):
    pos = 0
    for size in sizes:
        if pos >= len(data):
            break
        yield data[pos : pos + size]
        pos += size
    if pos < len(data):
        yield data[pos:]


class ChunkInvarianceTests(unittest.TestCase):
    def assert_same(self, document, size):
        expected = parse_document(document)
        actual = parse_document(document, chunk_size=size)
        self.assertEqual(actual.digest(), expected.digest())
        self.assertEqual(actual.to_dict(), expected.to_dict())

    def test_byte_chunks(self):
        self.assert_same(SPECIAL_DOCUMENT, 1)

    def test_fixed_small_chunks(self):
        for size in (2, 3, 5, 7, 11, 16, 31, 64, 127):
            self.assert_same(SPECIAL_DOCUMENT, size)

    def test_random_chunks(self):
        rng = random.Random(0xC0FFEE)
        expected = parse_document(SPECIAL_DOCUMENT)
        for _ in range(30):
            data = SPECIAL_DOCUMENT.encode()
            sizes = [rng.randint(1, 97) for _ in range(len(data))]
            parser = MarkdownParser()
            for part in chunks(data, sizes):
                parser.feed_into(part, lambda event: None)
            parser.finish_into(lambda event: None)
            self.assertEqual(parser.document.to_dict(), expected.to_dict())
            self.assertEqual(parser.document.digest(), expected.digest())

    def test_all_binary_splits(self):
        document = (
            "```\ncode\n```\n\n[r]: /u\n\n"
            "*a* [b][r]\n\n- x\n  - y\n"
        )
        expected = parse_document(document).digest()
        data = document.encode()
        for split in range(len(data) + 1):
            parser = MarkdownParser()
            parser.feed_into(data[:split], lambda event: None)
            parser.feed_into(data[split:], lambda event: None)
            parser.finish_into(lambda event: None)
            self.assertEqual(parser.document.digest(), expected, split)

    def test_event_digest_is_chunk_independent(self):
        expected = event_digest(parse_events(SPECIAL_DOCUMENT))
        for size in (1, 3, 7, 13, 64, 1024):
            self.assertEqual(
                event_digest(parse_events(SPECIAL_DOCUMENT, chunk_size=size)),
                expected,
            )

    def test_build_ast_does_not_change_events(self):
        expected = event_digest(parse_events(SPECIAL_DOCUMENT))
        parser = MarkdownParser()
        events = []
        data = SPECIAL_DOCUMENT.encode()
        for start in range(0, len(data), 17):
            parser.feed_into(data[start : start + 17], events.append)
        parser.finish_into(events.append)
        self.assertEqual(event_digest(events), expected)

    def test_forward_reference_flush_keeps_event_order(self):
        document = "[a][r]\n\n[r]: /u\n\n" + ("plain line\n" * 40)
        expected = event_digest(parse_events(document))
        parser = MarkdownParser()
        events = []
        for start in range(0, len(document), 3):
            parser.feed_into(document[start : start + 3], events.append)
        parser.finish_into(events.append)
        self.assertEqual(event_digest(events), expected)
        starts = sum(event.kind == "inline_start" for event in events)
        ends = sum(event.kind == "inline_end" for event in events)
        self.assertEqual(starts, ends)

    def test_crlf_and_cr_chunks(self):
        lf = "```\na\nb\n```\n\n- x\n  - y\n"
        crlf = lf.replace("\n", "\r\n")
        cr = lf.replace("\n", "\r")
        expected = parse_document(lf).digest()
        for document in (crlf, cr):
            for size in (1, 2, 5, 17):
                self.assertEqual(
                    parse_document(document, chunk_size=size).digest(), expected
                )

    def test_single_long_line_content_event_latency(self):
        document = "word " * 300000
        parser = MarkdownParser(build_ast=False)
        seen = []
        for start in range(0, len(document), 4096):
            parser.feed_into(document[start : start + 4096], seen.append)
            if any(event.kind == "block_start" for event in seen):
                break
        self.assertTrue(any(event.kind == "block_start" for event in seen))
        self.assertLessEqual(start + 4096, 128 * 1024)


if __name__ == "__main__":
    unittest.main()
