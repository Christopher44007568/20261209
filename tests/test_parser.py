from __future__ import annotations

import csv
import io
import random
import tempfile
import unittest
from pathlib import Path

from csvstream import (
    CSVParser,
    iter_bytes,
    iter_file,
    iter_records,
    iter_string,
    parse_csv,
    parse_file,
)

SAMPLE = (
    "id,name,note,empty\n"
    '1,"Alice\nA.","say ""hi""",\n'
    '2,Bob,"x,y",,\n'
    '"",,,\n'
)
SAMPLE_EXPECTED = [
    ["id", "name", "note", "empty"],
    ["1", "Alice\nA.", 'say "hi"', ""],
    ["2", "Bob", "x,y", "", ""],
    ["", "", "", ""],
]


def chunks_with_random_sizes(text: str, seed: int = 20261209):
    rng = random.Random(seed)
    offset = 0
    while offset < len(text):
        size = rng.randint(1, 11)
        yield text[offset : offset + size]
        offset += size


class ConsistencyTests(unittest.TestCase):
    def test_quoted_newlines_escaped_quotes_and_empty_fields(self):
        self.assertEqual(parse_csv(SAMPLE), SAMPLE_EXPECTED)

        for size in range(1, len(SAMPLE) + 1):
            with self.subTest(size=size):
                self.assertEqual(
                    list(iter_string(SAMPLE, chunk_size=size)),
                    SAMPLE_EXPECTED,
                )

    def test_random_text_chunk_boundaries(self):
        chunks = list(chunks_with_random_sizes(SAMPLE))
        self.assertEqual(list(iter_records(chunks)), SAMPLE_EXPECTED)

    def test_every_two_chunk_split(self):
        for split in range(len(SAMPLE) + 1):
            with self.subTest(split=split):
                chunks = [SAMPLE[:split], SAMPLE[split:]]
                self.assertEqual(
                    list(iter_records(chunks)), SAMPLE_EXPECTED
                )

    def test_byte_chunks_split_utf8_sequences(self):
        data = '名,备注\n张三,"第一行\n第二行"\n'
        encoded = data.encode("utf-8")
        expected = [["名", "备注"], ["张三", "第一行\n第二行"]]
        for size in range(1, len(encoded) + 1):
            with self.subTest(size=size):
                chunks = (
                    encoded[offset : offset + size]
                    for offset in range(0, len(encoded), size)
                )
                self.assertEqual(list(iter_bytes(chunks)), expected)

    def test_utf8_bom_and_quoted_crlf(self):
        data = b'\xef\xbb\xbfa,b\r\n"c,\r\nd",e\r\n'
        expected = [["a", "b"], ["c,\r\nd", "e"]]
        for size in (1, 2, 3, 5, 100):
            with self.subTest(size=size):
                chunks = (
                    data[offset : offset + size]
                    for offset in range(0, len(data), size)
                )
                self.assertEqual(list(iter_bytes(chunks)), expected)
                self.assertEqual(parse_csv(data), expected)

    def test_generated_documents_across_random_chunks(self):
        rng = random.Random(20261209)
        alphabet = "abc, \"'\n\r\t中"

        def field():
            if rng.random() < 0.25:
                return ""
            return "".join(
                rng.choice(alphabet) for _ in range(rng.randint(0, 12))
            )

        for case in range(200):
            rows = [
                [field() for _ in range(rng.randint(0, 5))]
                for _ in range(rng.randint(0, 8))
            ]
            output = io.StringIO()
            writer = csv.writer(
                output, lineterminator=rng.choice(["\n", "\r\n", "\r"])
            )
            writer.writerows(rows)
            document = output.getvalue()
            expected = parse_csv(document)
            with self.subTest(case=case):
                self.assertEqual(
                    list(
                        iter_string(
                            document, chunk_size=rng.randint(1, 20)
                        )
                    ),
                    expected,
                )
                parser = CSVParser()
                actual = []
                for chunk in chunks_with_random_sizes(
                    document, seed=case + 1
                ):
                    actual.extend(parser.feed(chunk))
                actual.extend(parser.close())
                self.assertEqual(actual, expected)


class LineEndingTests(unittest.TestCase):
    def test_crlf_lf_cr_and_blank_records(self):
        documents = [
            "a,b\r\nc,d\r\n\r\ne,,f\r\n",
            "a,b\nc,d\n\ne,,f\n",
            "a,b\rc,d\r\re,,f\r",
        ]
        for document in documents:
            expected = parse_csv(document)
            for size in range(1, len(document) + 1):
                with self.subTest(document=repr(document), size=size):
                    self.assertEqual(
                        list(iter_string(document, chunk_size=size)),
                        expected,
                    )

    def test_crlf_split_between_chunks(self):
        expected = [["a", "b"], ["c", "d"]]
        for stream in (
            iter_records(["a,b\r", "\nc,d\r\n"]),
            iter_records(["a,b\r\nc,d\r", "\n"]),
            iter_records(["a,b\r", "\nc,d\r", "\n"]),
        ):
            self.assertEqual(list(stream), expected)


class PushParserTests(unittest.TestCase):
    def _push_text(self, text: str, size: int):
        parser = CSVParser()
        records = []
        for offset in range(0, len(text), size):
            records.extend(parser.feed(text[offset : offset + size]))
        records.extend(parser.close())
        return records

    def test_text_chunks_from_one_character(self):
        for size in range(1, len(SAMPLE) + 1):
            with self.subTest(size=size):
                self.assertEqual(
                    self._push_text(SAMPLE, size), SAMPLE_EXPECTED
                )

    def test_bytes_chunks_from_one_byte(self):
        encoded = SAMPLE.encode("utf-8")
        for size in range(1, len(encoded) + 1):
            with self.subTest(size=size):
                parser = CSVParser()
                records = []
                for offset in range(0, len(encoded), size):
                    records.extend(
                        parser.feed_bytes(encoded[offset : offset + size])
                    )
                records.extend(parser.close())
                self.assertEqual(records, SAMPLE_EXPECTED)

    def test_close_flushes_record_without_newline(self):
        parser = CSVParser()
        self.assertEqual(parser.feed('a,"b'), [])
        self.assertEqual(parser.close(), [["a", "b"]])
        self.assertEqual(parser.close(), [])
        with self.assertRaises(ValueError):
            parser.feed("c,d\n")

    def test_pending_buffer_does_not_grow_after_complete_records(self):
        parser = CSVParser()
        for _ in range(1000):
            self.assertEqual(parser.feed("a,b,c\n"), [["a", "b", "c"]])
            self.assertEqual(parser.pending_chars, 0)
        self.assertEqual(parser.close(), [])


class FormatTests(unittest.TestCase):
    def test_semicolon_and_single_quote_dialect(self):
        document = "a;b;'x;y';''\n1;2;'a''b';3\n"
        expected = [["a", "b", "x;y", ""], ["1", "2", "a'b", "3"]]
        self.assertEqual(
            parse_csv(document, delimiter=";", quotechar="'"), expected
        )
        for size in range(1, len(document) + 1):
            with self.subTest(size=size):
                self.assertEqual(
                    list(
                        iter_string(
                            document,
                            chunk_size=size,
                            delimiter=";",
                            quotechar="'",
                        )
                    ),
                    expected,
                )

    def test_escapechar_crosses_chunk_boundary(self):
        document = 'a,b,"c\\"d\ne",f\n'
        expected = [["a", "b", 'c"d\ne', "f"]]
        self.assertEqual(
            parse_csv(document, escapechar="\\"), expected
        )
        for size in range(1, len(document) + 1):
            with self.subTest(size=size):
                self.assertEqual(
                    list(
                        iter_string(
                            document,
                            chunk_size=size,
                            escapechar="\\",
                        )
                    ),
                    expected,
                )

    def test_escapechar_escaped_newline_in_push_parser(self):
        document = "a,b\\\nc,d\n"
        expected = [["a", "b\nc", "d"]]
        self.assertEqual(
            parse_csv(document, escapechar="\\"), expected
        )
        parser = CSVParser(escapechar="\\")
        records = []
        for char in document:
            records.extend(parser.feed(char))
        records.extend(parser.close())
        self.assertEqual(records, expected)

    def test_skipinitialspace_with_quoted_newline(self):
        document = 'a, "b\nc",d\n'
        expected = [["a", "b\nc", "d"]]
        for size in range(1, len(document) + 1):
            with self.subTest(size=size):
                self.assertEqual(
                    list(
                        iter_string(
                            document,
                            chunk_size=size,
                            skipinitialspace=True,
                        )
                    ),
                    expected,
                )

    def test_custom_format_push_parser(self):
        document = "a;'b\nc';d\n"
        parser = CSVParser(delimiter=";", quotechar="'")
        records = []
        for char in document:
            records.extend(parser.feed(char))
        records.extend(parser.close())
        self.assertEqual(records, [["a", "b\nc", "d"]])


class FileTests(unittest.TestCase):
    def test_iter_file_matches_whole_file_parse(self):
        document = SAMPLE + "tail,no,newline"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sample.csv"
            path.write_bytes(document.encode("utf-8"))
            expected = parse_csv(document)
            self.assertEqual(parse_file(path, chunk_size=7), expected)
            for size in range(1, 40):
                with self.subTest(size=size):
                    self.assertEqual(
                        list(iter_file(path, chunk_size=size)), expected
                    )


class ValidationTests(unittest.TestCase):
    def test_empty_input(self):
        self.assertEqual(parse_csv(""), [])
        self.assertEqual(parse_csv(b""), [])
        self.assertEqual(list(iter_string("")), [])
        parser = CSVParser()
        self.assertEqual(parser.feed(""), [])
        self.assertEqual(parser.close(), [])

    def test_invalid_argument_types(self):
        with self.assertRaises(TypeError):
            parse_csv(123)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            list(iter_records([b"a,b\n"]))  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            list(iter_bytes(["a,b\n"]))  # type: ignore[list-item]
        with self.assertRaises(ValueError):
            list(iter_string("a,b\n", chunk_size=0))
        with self.assertRaises(TypeError):
            list(iter_string("a,b\n", chunk_size=True))
        with self.assertRaises(TypeError):
            CSVParser().feed(123)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
