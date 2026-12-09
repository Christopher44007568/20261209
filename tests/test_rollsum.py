from __future__ import annotations

import unittest
from array import array

from rollsum import DEFAULT_SEED, RollingHash, final_hash, hash_chunks, rolling_hash
from rollsum.reference import (
    reference_chunk_digests,
    reference_final_hash,
    reference_rolling_hash,
)


class SplitMix64:
    MASK = 0xFFFFFFFFFFFFFFFF

    def __init__(self, seed: int) -> None:
        self.state = seed & self.MASK

    def next(self) -> int:
        self.state = (self.state + 0x9E3779B97F4A7C15) & self.MASK
        value = self.state
        value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & self.MASK
        value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & self.MASK
        return value ^ (value >> 31)

    def below(self, bound: int) -> int:
        return self.next() % bound

    def bytes(self, length: int) -> bytes:
        return bytes(self.next() & 0xFF for _ in range(length))


def random_chunks(data: bytes, seed: int) -> list[bytes]:
    rng = SplitMix64(seed)
    chunks = []
    index = 0
    while index < len(data):
        if rng.below(11) == 0:
            chunks.append(b"")
        size = 1 + rng.below(97)
        chunks.append(data[index : index + size])
        index += size
    chunks.append(b"")
    return chunks


class ReferenceTests(unittest.TestCase):
    def test_fixed_lengths_and_seeds_match_python_reference(self) -> None:
        data = bytes(range(256)) * 4
        for seed in (DEFAULT_SEED, 0, 1, 42, 0xFFFFFFFFFFFFFFFF):
            for length in (0, 1, 2, 7, 255, 511, 1024):
                sample = data[:length]
                got = rolling_hash(sample, seed)
                want = reference_rolling_hash(sample, seed)
                self.assertEqual(got, want)
                self.assertEqual(final_hash(sample, seed), reference_final_hash(sample, seed))

    def test_random_input_matches_reference(self) -> None:
        data = SplitMix64(20261209).bytes(4096)
        self.assertEqual(rolling_hash(data), reference_rolling_hash(data))
        self.assertEqual(final_hash(data), reference_final_hash(data))

    def test_empty_input_is_zero_hash(self) -> None:
        self.assertEqual(rolling_hash(b""), array("Q"))
        self.assertEqual(final_hash(b""), 0)
        hasher = RollingHash()
        self.assertEqual(hasher.digest(), 0)
        self.assertEqual(hasher.update(b""), array("Q"))
        self.assertEqual(hasher.digest(), 0)

    def test_seed_changes_values(self) -> None:
        data = b"the same bytes, different table"
        self.assertNotEqual(rolling_hash(data, 1), rolling_hash(data, 2))
        self.assertNotEqual(final_hash(data, 1), final_hash(data, 2))


class ChunkingTests(unittest.TestCase):
    def test_random_chunking_matches_one_shot_scan(self) -> None:
        data = SplitMix64(7).bytes(8192)
        want = rolling_hash(data)
        for chunk_seed in range(12):
            chunks = random_chunks(data, chunk_seed)
            hasher = RollingHash()
            pieces = []
            for chunk in chunks:
                pieces.append(hasher.update(chunk))
            got = array("Q")
            for piece in pieces:
                got.extend(piece)
            self.assertEqual(got, want, f"chunk seed {chunk_seed}")
            self.assertEqual(hasher.digest(), want[-1] if want else 0)
            self.assertEqual(hasher.length, len(data))

    def test_empty_chunks_do_not_change_digest(self) -> None:
        hasher = RollingHash()
        data = b"abc"
        first = hasher.update(data, emit=False)
        for _ in range(100):
            self.assertEqual(hasher.update(b"", emit=False), first)
            self.assertEqual(hasher.update_chunks([b"", b""])[-1], first)
        self.assertEqual(hasher.length, 3)

    def test_update_chunks_batches_one_digest_per_chunk(self) -> None:
        data = SplitMix64(9).bytes(4097)
        for chunk_seed in range(5):
            chunks = random_chunks(data, chunk_seed)
            got = hash_chunks(chunks)
            want = reference_chunk_digests(chunks)
            self.assertEqual(got, want)
            self.assertEqual(got[-1], final_hash(data))

    def test_repeated_random_chunkings_are_bit_identical(self) -> None:
        data = SplitMix64(11).bytes(2048)
        chunks = random_chunks(data, 0)
        baseline = hash_chunks(chunks)
        for _repeat in range(12):
            self.assertEqual(hash_chunks(chunks), baseline)
        for chunk_seed in range(8):
            result = hash_chunks(random_chunks(data, chunk_seed))
            self.assertEqual(result[-1], final_hash(data))
            self.assertEqual(result[-1], baseline[-1])

    def test_incremental_state_survives_partial_and_oversized_chunks(self) -> None:
        data = SplitMix64(13).bytes(1000)
        one = RollingHash()
        one.update(data)
        many = RollingHash()
        cuts = [0, 1, 2, 31, 32, 33, 511, 512, 999, 1000]
        for start, end in zip(cuts, cuts[1:]):
            many.update(data[start:end])
        self.assertEqual(many.digest(), one.digest())
        self.assertEqual(many.length, one.length)


class InputAndLifecycleTests(unittest.TestCase):
    def test_bytes_bytearray_and_memoryview_agree(self) -> None:
        data = SplitMix64(17).bytes(333)
        mutable = bytearray(data)
        self.assertEqual(rolling_hash(mutable), rolling_hash(data))
        self.assertEqual(rolling_hash(memoryview(data)), rolling_hash(data))
        self.assertEqual(final_hash(mutable), final_hash(data))

    def test_invalid_seed_and_str_are_rejected(self) -> None:
        for bad in (-1, 1 << 64, True, 1.5):
            with self.assertRaises((TypeError, ValueError)):
                RollingHash(bad)
        with self.assertRaises(TypeError):
            rolling_hash("not bytes")
        with self.assertRaises(TypeError):
            hash_chunks(b"not a chunk list")

    def test_hasher_context_manager_and_close(self) -> None:
        with RollingHash(3) as hasher:
            self.assertEqual(hasher.update(b"abc", emit=False), final_hash(b"abc", 3))
        with self.assertRaises(ValueError):
            hasher.digest()
        with self.assertRaises(ValueError):
            hasher.update(b"x")

    def test_reset_returns_exact_initial_state(self) -> None:
        hasher = RollingHash(5)
        hasher.update(b"first")
        hasher.reset()
        self.assertEqual(hasher.digest(), 0)
        self.assertEqual(hasher.length, 0)
        self.assertEqual(hasher.update(b"second", emit=False), final_hash(b"second", 5))


if __name__ == "__main__":
    unittest.main()
