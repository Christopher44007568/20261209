from __future__ import annotations

import random
import unittest

from arcstream import ArcReader

from tests.test_roundtrip import build_archive


class FuzzRecoveryTests(unittest.TestCase):
    def test_random_damage_never_crashes_and_keeps_report_consistent(self):
        entries = [
            ("a", b"alpha", 0),
            ("dir/b", bytes(range(256)) * 30, 0),
            ("c", b"", 0),
            ("d/" + "n" * 1000, b"delta" * 1000, 0),
        ]
        original = build_archive(entries, chunk_size=1500)
        rng = random.Random(20261209)

        for iteration in range(40):
            data = bytearray(original)
            for _ in range(rng.randint(1, 5)):
                choice = rng.randrange(4)
                if choice == 0:
                    del data[rng.randrange(len(data)):]
                elif choice == 1:
                    position = rng.randrange(len(data))
                    data[position] ^= 1 << rng.randrange(8)
                elif choice == 2:
                    position = rng.randrange(len(data))
                    data[position:position] = bytes(rng.randrange(1, 32))
                else:
                    data.extend(b"\x00" * rng.randrange(0, 200))

            reader = ArcReader()
            feed = rng.choice((1, 3, 17, 64, 4096))
            chunks = (
                bytes(data[offset : offset + feed])
                for offset in range(0, len(data), feed)
            )
            events = list(reader.iter_chunks(chunks))
            report = reader.finish()
            self.assertGreaterEqual(report.packet_count, 0)
            self.assertEqual(len(events), sum(
                1
                for event in events
                if type(event).__name__ in {"EntryStart", "EntryData", "EntryEnd"}
            ))
            self.assertIsInstance(report.ok, bool)
            for entry_id in report.missing:
                self.assertLess(entry_id, len(entries) + 1)
            if report.ok:
                self.assertEqual(report.crc_mismatches, [])
                self.assertEqual(report.size_mismatches, [])
                self.assertFalse(
                    any(not item.zero_bytes for item in report.corrupt_packets)
                )


if __name__ == "__main__":
    unittest.main()
