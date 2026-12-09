from __future__ import annotations

import gc
import random
import unittest

import fastlex
from fastlex import (
    DiagnosticCode,
    LexError,
    Lexer,
    TokenFlag,
    TokenKind,
    scan,
    scan_many,
    tokenize,
    tokenize_many,
)


def signature(tokens):
    return [
        (
            token.kind,
            token.flags,
            token.start,
            token.end,
            token.char_start,
            token.char_end,
        )
        for token in tokens
    ]


class TokenTests(unittest.TestCase):
    def test_basic_tokens_and_byte_char_ranges(self):
        batch = scan(b'{"a":[1,true,null]}')
        self.assertEqual(
            signature(batch),
            signature(tokenize(b'{"a":[1,true,null]}')),
        )
        self.assertEqual(
            [token.kind for token in batch],
            [
                TokenKind.OBJECT_START,
                TokenKind.STRING,
                TokenKind.COLON,
                TokenKind.ARRAY_START,
                TokenKind.NUMBER,
                TokenKind.COMMA,
                TokenKind.TRUE,
                TokenKind.COMMA,
                TokenKind.NULL,
                TokenKind.ARRAY_END,
                TokenKind.OBJECT_END,
            ],
        )
        self.assertEqual(batch[1].byte_range, (1, 4))
        self.assertEqual(batch[1].char_range, (1, 4))
        self.assertEqual(batch[1].value, "a")
        self.assertEqual(batch[-1].byte_range, (18, 19))

    def test_whitespace_and_eof_options(self):
        base = scan(b" \t{}")
        self.assertEqual([t.kind for t in base],
                         [TokenKind.OBJECT_START, TokenKind.OBJECT_END])
        with_ws = scan(b" \t{}", include_whitespace=True, include_eof=True)
        self.assertEqual(
            [t.kind for t in with_ws],
            [
                TokenKind.WHITESPACE,
                TokenKind.OBJECT_START,
                TokenKind.OBJECT_END,
                TokenKind.EOF,
            ],
        )
        self.assertEqual(with_ws[0].byte_range, (0, 2))
        self.assertEqual(with_ws[-1].byte_range, (4, 4))

    def test_string_escapes_decode_to_expected_text(self):
        raw = br'{"simple":"a\n\t\"\\\/","unicode":"\u4f60","pair":"\uD83D\uDE00"}'
        batch = scan(raw)
        strings = [token for token in batch if token.kind == TokenKind.STRING]
        self.assertEqual(
            [token.value for token in strings],
            ["simple", "a\n\t\"\\/", "unicode", "你", "pair", "😀"],
        )
        self.assertTrue(all(token.valid for token in strings))

    def test_unicode_literal_and_escaped_span(self):
        literal = scan('"你"'.encode())
        escaped = scan(br'"\u4f60"')
        self.assertEqual(literal[0].kind, TokenKind.STRING)
        self.assertEqual(escaped[0].kind, TokenKind.STRING)
        self.assertEqual(literal[0].value, "你")
        self.assertEqual(escaped[0].value, "你")
        self.assertEqual(literal[0].byte_range, (0, 5))
        self.assertEqual(literal[0].char_range, (0, 3))
        self.assertEqual(escaped[0].byte_range, (0, 8))
        self.assertEqual(escaped[0].char_range, (0, 8))

    def test_str_and_utf8_bytes_have_identical_tokens(self):
        text = '{"键":["值",1]}'
        encoded = text.encode("utf-8")
        self.assertEqual(signature(scan(text)), signature(scan(encoded)))
        self.assertEqual([t.value for t in scan(text)],
                         [t.value for t in scan(encoded)])


class TruncationTests(unittest.TestCase):
    def test_incomplete_tokens_keep_stable_start_and_end(self):
        cases = [
            (b'"abc', TokenKind.STRING, 4, TokenFlag.UNTERMINATED),
            (b'"abc\\', TokenKind.STRING, 5, TokenFlag.INVALID_ESCAPE),
            (br'"\u12', TokenKind.STRING, 5, TokenFlag.INVALID_UNICODE),
            (b"tru", TokenKind.TRUE, 3, TokenFlag.INCOMPLETE),
            (b"fals", TokenKind.FALSE, 4, TokenFlag.INCOMPLETE),
            (b"nul", TokenKind.NULL, 3, TokenFlag.INCOMPLETE),
            (b"1e-", TokenKind.NUMBER, 3, TokenFlag.INVALID_NUMBER),
            (b"-", TokenKind.NUMBER, 1, TokenFlag.INVALID_NUMBER),
        ]
        for raw, kind, end, flag in cases:
            token = scan(raw)[0]
            self.assertEqual(token.kind, kind, raw)
            self.assertEqual(token.byte_range, (0, end), raw)
            self.assertEqual(token.char_range, (0, end), raw)
            self.assertNotEqual(token.flags & int(flag), 0, raw)
            self.assertTrue(token.incomplete, raw)

    def test_every_byte_prefix_preserves_completed_tokens(self):
        document = br'{"key":"\u4f60","array":[true,false,null,-1.25e2],"x":"\ud83d\ude00"}'
        full = scan(document)
        for cut in range(len(document) + 1):
            prefix = scan(document[:cut])
            completed = [
                token for token in full
                if token.end <= cut
            ]
            self.assertEqual(signature(prefix)[:len(completed)],
                             signature(completed),
                             f"cut={cut}")
            for token in prefix:
                self.assertLessEqual(token.end, cut)

    def test_truncated_escape_is_not_silently_dropped(self):
        token = scan(b'"abc\\u12')[0]
        self.assertEqual(token.raw_bytes, b'"abc\\u12')
        self.assertEqual(token.byte_range, (0, 8))
        self.assertTrue(token.incomplete)
        self.assertFalse(token.valid)


class InvalidInputTests(unittest.TestCase):
    def test_control_character_and_invalid_escape(self):
        control = scan(b'"a\nb"')
        self.assertEqual(control[0].byte_range, (0, 5))
        self.assertNotEqual(
            control[0].flags & int(TokenFlag.CONTROL_CHARACTER), 0
        )
        self.assertEqual(
            [d.code for d in control.diagnostics()],
            [DiagnosticCode.CONTROL_CHARACTER],
        )

        escape = scan(br'"\q"')
        self.assertNotEqual(
            escape[0].flags & int(TokenFlag.INVALID_ESCAPE), 0
        )
        self.assertEqual(escape[0].value, "\\q")
        with self.assertRaises(LexError):
            escape[0].decode(strict=True)

    def test_lone_surrogate_and_bad_utf8_are_flagged(self):
        lone = scan(br'"\uD800"')
        self.assertNotEqual(lone[0].flags & int(TokenFlag.INVALID_UNICODE), 0)
        self.assertEqual(lone[0].value, "\ufffd")
        self.assertEqual([d.code for d in lone.diagnostics()],
                         [DiagnosticCode.LONE_SURROGATE])

        bad = scan(b'"\xff"')
        self.assertNotEqual(bad[0].flags & int(TokenFlag.INVALID_UTF8), 0)
        self.assertEqual(bad[0].char_range, (0, 3))
        self.assertEqual([d.code for d in bad.diagnostics()],
                         [DiagnosticCode.INVALID_UTF8])
        relaxed = scan(b'"\xff"', validate_utf8=False)
        self.assertEqual(relaxed[0].flags, 0)
        self.assertEqual(relaxed.diagnostics(), [])

    def test_invalid_number_ranges(self):
        for raw in (b"00", b"1.", b"1e+"):
            batch = scan(raw)
            self.assertFalse(batch[0].valid, raw)
            self.assertNotEqual(
                batch[0].flags & int(TokenFlag.INVALID_NUMBER), 0
            )


class BatchTests(unittest.TestCase):
    def test_batch_matches_individual_scans(self):
        inputs = [
            b"{}",
            '你'.encode(),
            br'"\u4f60"',
            b'"abc',
            b"tru",
            b"1e-",
            b"",
        ]
        batches = scan_many(inputs)
        self.assertEqual(len(batches), len(inputs))
        for raw, batch in zip(inputs, batches):
            single = scan(raw)
            self.assertEqual(signature(batch), signature(single))
            self.assertEqual([d.code for d in batch.diagnostics()],
                             [d.code for d in single.diagnostics()])

    def test_tokenize_many_uses_one_batch_shape(self):
        inputs = [b'{"a":1}', b'"x"', b"\xff"]
        folded = tokenize_many(inputs)
        individual = [tokenize(item) for item in inputs]
        self.assertEqual(
            [signature(result) for result in folded],
            [signature(result) for result in individual],
        )

    def test_token_and_batch_lifetime_is_independent_of_scan_call(self):
        tokens = []
        for _ in range(100):
            batch = scan_many([b'{"long":"' + b"x" * 1024 + b'"}'])[0]
            tokens.append(batch[1])
        gc.collect()
        for token in tokens:
            self.assertEqual(token.raw_bytes, b'"long"')
        self.assertEqual(tokens[-1].value, "long")

    def test_lexer_class_and_aliases(self):
        lexer = Lexer(include_eof=True)
        batch = lexer.scan(b"{}")
        self.assertEqual(batch[-1].kind, TokenKind.EOF)
        self.assertEqual(signature(fastlex.lex(b"[]")),
                         signature(tokenize(b"[]")))
        self.assertEqual(
            [[t.kind for t in item] for item in fastlex.lex_many([b"{}", b"[]"])],
            [[TokenKind.OBJECT_START, TokenKind.OBJECT_END],
             [TokenKind.ARRAY_START, TokenKind.ARRAY_END]],
        )

    def test_deterministic_random_bytes_batch_invariance(self):
        alphabet = (
            b'{}[],:"\\/tfnrue0123456789.eE+- \t\n\r'
            b"\x00\x01\x7f\x80\xc0\xe4\xbd\xa0\xff"
        )
        rng = random.Random(20261209)
        inputs = [
            bytes(rng.choice(alphabet) for _ in range(rng.randrange(120)))
            for _ in range(2000)
        ]
        batches = scan_many(inputs)
        for raw, batch in zip(inputs, batches):
            single = scan(raw)
            self.assertEqual(signature(batch), signature(single))
            previous_end = 0
            for token in batch:
                self.assertLessEqual(previous_end, token.start)
                self.assertLessEqual(token.start, token.end)
                self.assertLessEqual(token.end, len(raw))
                previous_end = token.end


if __name__ == "__main__":
    unittest.main()
