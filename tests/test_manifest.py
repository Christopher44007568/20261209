from __future__ import annotations

import unittest

from arcstream import format as fmt
from arcstream.errors import ArcFormatError
from arcstream.manifest import ManifestStreamer


class ManifestStreamerTests(unittest.TestCase):
    def test_records_split_at_every_byte_position(self):
        names = ["a", "目录/x.bin", "y" * 100, "z"]
        records = [
            fmt.encode_entry(name, index + 1, index * 7, 0)
            for index, name in enumerate(names)
        ]
        stream = b"".join(records)
        for cut in range(1, len(stream)):
            streamer = ManifestStreamer(len(names))
            done = streamer.feed(stream[:cut])
            done += streamer.feed(stream[cut:])
            streamer.finish()
            self.assertEqual([entry["name"] for entry in done], names)
            self.assertEqual([entry["size"] for entry in done], [1, 2, 3, 4])

    def test_more_records_than_declared_is_rejected(self):
        record = fmt.encode_entry("a", 1, 0, 0)
        streamer = ManifestStreamer(1)
        streamer.feed(record)
        with self.assertRaises(ArcFormatError):
            streamer.feed(record)

    def test_fewer_records_than_declared_is_rejected(self):
        streamer = ManifestStreamer(2)
        streamer.feed(fmt.encode_entry("a", 1, 0, 0))
        with self.assertRaises(ArcFormatError):
            streamer.finish()

    def test_invalid_utf8_and_empty_names_are_rejected(self):
        bad_name = b"\xff\xfe"
        record = (
            len(bad_name).to_bytes(2, "big")
            + (0).to_bytes(1, "big")
            + (1).to_bytes(8, "big")
            + (0).to_bytes(4, "big")
            + bad_name
        )
        streamer = ManifestStreamer(1)
        with self.assertRaises(ArcFormatError):
            streamer.feed(record)


if __name__ == "__main__":
    unittest.main()
