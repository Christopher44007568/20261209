from __future__ import annotations

import io
import os
import tempfile
import unittest

from http_chunked import (
    ChunkedDecodeError,
    ChunkedDecoder,
    InvalidChunkSize,
    InvalidLineEnding,
    InvalidTrailer,
    LineTooLong,
    TruncatedStream,
    decode,
    encode,
    encode_chunk,
    iter_chunks,
    iter_file,
    iter_wire,
)


def run_splits(wire: bytes, size: int):
    """Feed ``wire`` in fixed-size pieces, return payload and error type."""
    decoder = ChunkedDecoder()
    output = bytearray()
    error = None
    try:
        for offset in range(0, len(wire), size):
            output.extend(decoder.feed(wire[offset : offset + size]))
        decoder.finish()
    except ChunkedDecodeError as exc:
        error = type(exc)
    return bytes(output), error, decoder


class DecodeTests(unittest.TestCase):
    def test_basic_decode(self) -> None:
        wire = b"5\r\nhello\r\n6\r\n world\r\n0\r\n\r\n"
        payload, trailers = decode(wire)
        self.assertEqual(payload, b"hello world")
        self.assertEqual(trailers, [])

    def test_empty_body(self) -> None:
        payload, trailers = decode(b"0\r\n\r\n")
        self.assertEqual(payload, b"")
        self.assertEqual(trailers, [])

    def test_extensions_are_skipped(self) -> None:
        wire = (
            b"4;name=value\r\nwiki\r\n"
            b"0;x=1;y=2\r\n\r\n"
        )
        payload, _ = decode(wire)
        self.assertEqual(payload, b"wiki")

    def test_trailers_are_collected(self) -> None:
        wire = (
            b"3\r\nabc\r\n0\r\n"
            b"ETag: \"v1\"\r\n"
            b"X-Checksum:\t42  \r\n"
            b"\r\n"
        )
        payload, trailers = decode(wire)
        self.assertEqual(payload, b"abc")
        self.assertEqual(
            trailers,
            [(b"ETag", b'"v1"'), (b"X-Checksum", b"42")],
        )

    def test_round_trip_with_encoder(self) -> None:
        payload = os.urandom(5000)
        wire = encode(
            payload,
            37,
            trailers=[(b"X-Test", b"1"), (b"ETag", b"abc")],
        )
        decoded, trailers = decode(wire)
        self.assertEqual(decoded, payload)
        self.assertEqual(
            trailers, [(b"X-Test", b"1"), (b"ETag", b"abc")]
        )


class BoundaryTests(unittest.TestCase):
    def assert_stable(self, wire: bytes, expect_error=None) -> None:
        reference_output, reference_error, _ = run_splits(wire, len(wire) or 1)
        if expect_error is not None:
            self.assertTrue(
                issubclass(reference_error, expect_error),
                f"{reference_error} not subclass of {expect_error}",
            )
        for size in range(1, len(wire) + 1):
            output, error, decoder = run_splits(wire, size)
            self.assertEqual(output, reference_output, f"split size {size}")
            self.assertEqual(error, reference_error, f"split size {size}")
            if error is None:
                self.assertTrue(decoder.complete)

    def test_every_split_point_matches(self) -> None:
        payload = bytes(range(256)) * 4
        wire = encode(payload, 13)
        self.assert_stable(wire)

    def test_split_points_with_extensions_and_trailers(self) -> None:
        wire = (
            b"a;ext=v\r\n0123456789\r\n"
            b"7\r\nabcdefg\r\n"
            b"0\r\nX-A: 1\r\nX-B: two\r\n\r\n"
        )
        self.assert_stable(wire)

    def test_one_byte_feed_large_stream(self) -> None:
        payload = os.urandom(20_000)
        wire = encode(payload, 257)
        output, error, decoder = run_splits(wire, 1)
        self.assertIsNone(error)
        self.assertEqual(output, payload)
        self.assertEqual(decoder.pending_bytes, 0)

    def test_random_split_sizes(self) -> None:
        payload = os.urandom(30_000)
        wire = encode(payload, 100)
        decoder = ChunkedDecoder()
        output = bytearray()
        offset = 0
        while offset < len(wire):
            step = (offset * 7 + 13) % 64 + 1
            output.extend(decoder.feed(wire[offset : offset + step]))
            offset += step
        decoder.finish()
        self.assertEqual(bytes(output), payload)

    def test_crlf_split_across_feeds(self) -> None:
        pieces = [b"5\r", b"\nhel", b"lo\r", b"\n0\r\n", b"\r\n"]
        decoder = ChunkedDecoder()
        output = b"".join(decoder.feed(piece) for piece in pieces)
        decoder.finish()
        self.assertEqual(output, b"hello")

    def test_payload_ending_in_cr_all_cuts(self) -> None:
        wire = b"3\r\nab\r\r\n0\r\n\r\n"
        for cut in range(1, len(wire) + 1):
            decoder = ChunkedDecoder()
            output = bytearray()
            for offset in range(0, len(wire), cut):
                output.extend(decoder.feed(wire[offset : offset + cut]))
            decoder.finish()
            self.assertEqual(bytes(output), b"ab\r", cut)

    def test_malformed_stream_error_is_stable(self) -> None:
        cases = [
            b"z\r\nabcd\r\n0\r\n\r\n",
            b"5\r\nhelloX\n0\r\n\r\n",
            b"5\nhello\r\n0\r\n\r\n",
            b"3\r\nab\r\n0\r\nbad-trailer\r\n\r\n",
            b";\r\nabc\r\n0\r\n\r\n",
            b"1g\r\na\r\n0\r\n\r\n",
        ]
        for wire in cases:
            with self.subTest(wire=wire):
                self.assert_stable(wire, expect_error=ChunkedDecodeError)

    def test_empty_extension_is_legal(self) -> None:
        payload, trailers = decode(b"3;\r\nabc\r\n0\r\n\r\n")
        self.assertEqual(payload, b"abc")
        self.assertEqual(trailers, [])

    def test_truncation_is_reported_at_finish(self) -> None:
        # A short chunk cannot be distinguished from a split feed until the
        # caller declares the stream complete; the prefix must stay stable.
        wire = b"9\r\nshort\r\n0\r\n\r\n"
        outputs = set()
        for size in range(1, len(wire) + 1):
            output, error, decoder = run_splits(wire, size)
            self.assertEqual(error, TruncatedStream)
            self.assertTrue(decoder.failed)
            outputs.add(output)
        self.assertEqual(outputs, {b"short\r\n0"})


class ErrorTests(unittest.TestCase):
    def test_error_types(self) -> None:
        with self.assertRaises(InvalidChunkSize):
            decode(b";\r\n0\r\n\r\n")
        with self.assertRaises(InvalidChunkSize):
            decode(b"10g\r\n0\r\n\r\n")
        with self.assertRaises(InvalidLineEnding):
            decode(b"3\nabc\r\n0\r\n\r\n")
        with self.assertRaises(InvalidTrailer):
            decode(b"0\r\nnolength-colon\r\n\r\n")
        with self.assertRaises(TruncatedStream):
            decoder = ChunkedDecoder()
            decoder.feed(b"3\r\nab")
            decoder.finish()

    def test_failed_state_is_sticky(self) -> None:
        decoder = ChunkedDecoder()
        with self.assertRaises(ChunkedDecodeError):
            decoder.feed(b"xx\r\n")
        self.assertTrue(decoder.failed)
        with self.assertRaises(ChunkedDecodeError):
            decoder.feed(b"0\r\n\r\n")
        with self.assertRaises(ChunkedDecodeError):
            decoder.finish()

    def test_data_after_end_rejected(self) -> None:
        decoder = ChunkedDecoder()
        decoder.feed(b"0\r\n\r\n")
        self.assertTrue(decoder.complete)
        with self.assertRaises(ChunkedDecodeError):
            decoder.feed(b"extra")
        # Empty feeds remain harmless once the stream is complete.
        self.assertEqual(decoder.feed(b""), b"")

    def test_line_size_limit(self) -> None:
        decoder = ChunkedDecoder(max_line_size=8)
        with self.assertRaises(LineTooLong):
            decoder.feed(b"123456789\r\n")

    def test_trailer_size_limit(self) -> None:
        wire = b"0\r\n" + b"X: " + b"a" * 100 + b"\r\n\r\n"
        decoder = ChunkedDecoder(max_trailer_size=16)
        with self.assertRaises(LineTooLong):
            decoder.feed(wire)


class ConvenienceTests(unittest.TestCase):
    def test_iter_chunks(self) -> None:
        payload = os.urandom(10_000)
        wire = encode(payload, 64)
        pieces = [wire[i : i + 33] for i in range(0, len(wire), 33)]
        self.assertEqual(b"".join(iter_chunks(pieces)), payload)

    def test_iter_wire_and_file(self) -> None:
        payload = os.urandom(12_000)
        with tempfile.NamedTemporaryFile() as handle:
            for piece in iter_wire(payload, 128):
                handle.write(piece)
            handle.flush()
            streamed = b"".join(iter_file(handle.name, read_size=512))
        self.assertEqual(streamed, payload)

    def test_iter_file_open_handle(self) -> None:
        payload = b"stream me please"
        wire = encode(payload, 4)
        self.assertEqual(b"".join(iter_file(io.BytesIO(wire))), payload)

    def test_encode_chunk(self) -> None:
        self.assertEqual(
            encode_chunk(b"ab", [b"x=1"]),
            b"2;x=1\r\nab\r\n",
        )
