from __future__ import annotations

import sys
import tempfile
import unittest
from array import array
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from stringdict import StringDictionary, UnknownTokenError  # noqa: E402


class StringDictionarySemanticsTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "dictionary.sd"
        self.dictionary = StringDictionary(expected_tokens=64, path=self.path)

    def tearDown(self) -> None:
        self.dictionary.close()

    def test_same_string_has_one_stable_id_and_sequential_ids(self) -> None:
        self.assertEqual(self.dictionary.add("hello"), 1)
        self.assertEqual(self.dictionary.add("world"), 2)
        self.assertEqual(self.dictionary.add("hello"), 1)
        self.assertEqual(self.dictionary.add("world"), 2)
        self.assertEqual(len(self.dictionary), 2)
        self.assertEqual(self.dictionary.get_id("hello"), 1)
        self.assertEqual(self.dictionary.get_id("world"), 2)

    def test_duplicate_encoding_does_not_create_ids(self) -> None:
        tokens = b"alpha\nbeta\nalpha\ngamma\nbeta\n"
        first = self.dictionary.encode_bytes(tokens)
        second = self.dictionary.encode_bytes(tokens)
        self.assertEqual(list(first), [1, 2, 1, 3, 2])
        self.assertEqual(list(second), list(first))
        self.assertEqual(len(self.dictionary), 3)
        self.assertEqual(self.dictionary.decode(1), "alpha")
        self.assertEqual(self.dictionary.decode(2), "beta")
        self.assertEqual(self.dictionary.decode(3), "gamma")

    def test_decode_is_repeated_and_roundtrips_unicode_and_bytes(self) -> None:
        values = ["", "a", "token_0000000", "中文 token 🚀", "line\nwith newline?"]
        ids = [self.dictionary.add(value) for value in values]
        for identifier, value in zip(ids, values):
            self.assertEqual(self.dictionary.decode(identifier), value)
            self.assertEqual(self.dictionary.decode(identifier), value)
            self.assertEqual(self.dictionary.decode_bytes(identifier), value.encode("utf-8"))

    def test_insertion_order_determines_first_id_but_duplicates_do_not_remap(self) -> None:
        first = StringDictionary(expected_tokens=16)
        try:
            self.assertEqual(first.encode_many(["a", "b", "c"]), [1, 2, 3])
            self.assertEqual(first.encode_many(["c", "a", "b", "a", "c"]), [3, 1, 2, 1, 3])
        finally:
            first.close()

        reordered = StringDictionary(expected_tokens=16)
        try:
            self.assertEqual(reordered.encode_many(["c", "b", "a"]), [1, 2, 3])
            self.assertEqual(reordered.decode(1), "c")
            self.assertEqual(reordered.decode(2), "b")
            self.assertEqual(reordered.decode(3), "a")
        finally:
            reordered.close()

    def test_delete_and_readd_keeps_id_and_increments_version(self) -> None:
        identifier = self.dictionary.add("versioned-token")
        self.assertEqual(self.dictionary.record_info(identifier).version, 1)
        self.assertTrue(self.dictionary.delete("versioned-token"))
        info = self.dictionary.record_info(identifier)
        self.assertFalse(info.active)
        self.assertEqual(info.version, 2)
        self.assertFalse(self.dictionary.delete("versioned-token"))

        self.assertEqual(self.dictionary.add("versioned-token"), identifier)
        info = self.dictionary.record_info(identifier)
        self.assertTrue(info.active)
        self.assertEqual(info.version, 3)
        self.assertEqual(self.dictionary.decode(identifier), "versioned-token")
        self.assertFalse(self.dictionary.delete("missing-token"))

    def test_custom_separator_and_cr_normalization(self) -> None:
        custom = self.dictionary.encode_bytes(b"a|b|c", separator=b"|")
        self.assertEqual(list(custom), [1, 2, 3])
        crlf = self.dictionary.encode_bytes(b"alpha\r\nbeta\r\n")
        self.assertEqual(list(crlf), [4, 5])
        self.assertEqual(self.dictionary.decode(4), "alpha")
        self.assertEqual(self.dictionary.decode(5), "beta")

    def test_unknown_token_without_create_is_rejected(self) -> None:
        output = array("I", [0]) * 4
        with self.assertRaises(UnknownTokenError):
            self.dictionary.encode_into(b"missing\n", output, create=False)

    def test_output_capacity_overflow_is_reported(self) -> None:
        self.dictionary.add("a")
        output = array("I", [0])
        with self.assertRaises(ValueError):
            self.dictionary.encode_into(b"a\nb\n", output, create=False)

    def test_empty_fields_and_terminal_newline_semantics(self) -> None:
        data = b"\na\n\nx\n"
        kept = self.dictionary.encode_bytes(data, keep_empty=True)
        self.assertEqual(list(kept), [1, 2, 1, 3])
        self.assertEqual([self.dictionary.decode(identifier) for identifier in kept], ["", "a", "", "x"])

        output = array("I", [0]) * 4
        for workers in (1, 2, 4):
            count, _ = self.dictionary.encode_into(
                data, output, create=False, keep_empty=True, workers=workers
            )
            self.assertEqual(count, 4)
            self.assertEqual(list(output), [1, 2, 1, 3])

        skipped = self.dictionary.encode_bytes(data, keep_empty=False)
        self.assertEqual(list(skipped), [2, 3])


class StringDictionaryPersistenceTests(unittest.TestCase):
    def test_restart_preserves_ids_versions_and_deleted_state(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "nested" / "dict.sd"
            dictionary = StringDictionary(expected_tokens=32, path=path)
            first = dictionary.add("stable")
            second = dictionary.add("another")
            dictionary.delete("stable")
            dictionary.add("stable")
            dictionary.add("later")
            dictionary.save()
            dictionary.close()

            restarted = StringDictionary.load(path)
            try:
                self.assertEqual(len(restarted), 3)
                self.assertEqual(restarted.get_id("stable"), first)
                self.assertEqual(restarted.get_id("another"), second)
                self.assertEqual(restarted.get_id("later"), 3)
                info = restarted.record_info(first)
                self.assertEqual((info.version, info.active), (3, True))
                self.assertEqual(restarted.decode(first), "stable")
                self.assertEqual(restarted.decode(second), "another")
                self.assertEqual(restarted.decode(3), "later")

                restarted.delete("stable")
                restarted.save()
            finally:
                restarted.close()

            reloaded = StringDictionary(path=path)
            try:
                info = reloaded.record_info(first)
                self.assertEqual((info.version, info.active), (4, False))
                self.assertEqual(reloaded.decode(first), "stable")
                self.assertEqual(reloaded.get_id("stable"), first)
            finally:
                reloaded.close()

    def test_snapshot_is_binary_and_does_not_depend_on_insertion_call_order_after_load(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "dict.sd"
            dictionary = StringDictionary(expected_tokens=16)
            dictionary.encode_many(["z", "a", "m"])
            dictionary.save(path)
            dictionary.close()
            self.assertTrue(path.read_bytes().startswith(b"STRDICT1"))

            loaded = StringDictionary.load(path)
            try:
                self.assertEqual([loaded.decode(i) for i in range(1, 4)], ["z", "a", "m"])
                self.assertEqual(loaded.encode_many(["m", "z", "a"]), [3, 1, 2])
            finally:
                loaded.close()


class ParallelEncodingTests(unittest.TestCase):
    def test_parallel_matches_serial_order_for_irregular_corpus(self) -> None:
        corpus = (
            "a\n"
            "token_0000000\n"
            "x\n"
            "中文 token\n"
            "two words with spaces\n"
            "token_0199999\n"
            "short\n"
        ).encode("utf-8") * 37
        dictionary = StringDictionary(expected_tokens=64)
        try:
            view = dictionary.encode_bytes(corpus)
            count = len(view)
            serial = array("I", [0]) * count
            serial_count, checksum = dictionary.encode_into(
                corpus, serial, create=False, compute_checksum=True
            )
            self.assertEqual(serial_count, count)
            self.assertIsNotNone(checksum)
            for workers in (2, 4, 8):
                parallel = array("I", [0]) * count
                parallel_count, _ = dictionary.encode_into(
                    corpus, parallel, create=False, workers=workers
                )
                self.assertEqual(parallel_count, count)
                self.assertEqual(list(parallel), list(serial))
        finally:
            dictionary.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
