from __future__ import annotations

import struct
from enum import IntEnum, IntFlag
from typing import Iterable, Iterator, Sequence

from . import _native


class TokenKind(IntEnum):
    INVALID = 0
    WHITESPACE = 1
    STRING = 2
    NUMBER = 3
    TRUE = 4
    FALSE = 5
    NULL = 6
    OBJECT_START = 7
    OBJECT_END = 8
    ARRAY_START = 9
    ARRAY_END = 10
    COLON = 11
    COMMA = 12
    EOF = 13


class TokenFlag(IntFlag):
    NONE = 0
    INCOMPLETE = 1 << 0
    UNTERMINATED = 1 << 1
    INVALID_ESCAPE = 1 << 2
    INVALID_UNICODE = 1 << 3
    INVALID_UTF8 = 1 << 4
    INVALID_NUMBER = 1 << 5
    CONTROL_CHARACTER = 1 << 6
    INVALID_KEYWORD = 1 << 7


class DiagnosticCode(IntEnum):
    INVALID_CHARACTER = 0
    INVALID_UTF8 = 1
    UNTERMINATED_STRING = 2
    INVALID_ESCAPE = 3
    INVALID_UNICODE_ESCAPE = 4
    LONE_SURROGATE = 5
    CONTROL_CHARACTER = 6
    INVALID_NUMBER = 7


_KIND_NAMES = (
    "invalid",
    "whitespace",
    "string",
    "number",
    "true",
    "false",
    "null",
    "object_start",
    "object_end",
    "array_start",
    "array_end",
    "colon",
    "comma",
    "eof",
)
_DIAGNOSTIC_NAMES = (
    "invalid_character",
    "invalid_utf8",
    "unterminated_string",
    "invalid_escape",
    "invalid_unicode_escape",
    "lone_surrogate",
    "control_character",
    "invalid_number",
)

_INVALID_FLAGS = int(
    TokenFlag.INVALID_ESCAPE
    | TokenFlag.INVALID_UNICODE
    | TokenFlag.INVALID_UTF8
    | TokenFlag.INVALID_NUMBER
    | TokenFlag.CONTROL_CHARACTER
    | TokenFlag.INVALID_KEYWORD
)
_INCOMPLETE_FLAGS = int(TokenFlag.INCOMPLETE | TokenFlag.UNTERMINATED)
_TOKEN_STRUCT = struct.Struct("=BxHIIII")
_DIAGNOSTIC_STRUCT = struct.Struct("=B3xIIII")

if _TOKEN_STRUCT.size != _native.TOKEN_RECORD_SIZE:
    raise ImportError("fastlex token record layout mismatch")
if _DIAGNOSTIC_STRUCT.size != _native.DIAGNOSTIC_RECORD_SIZE:
    raise ImportError("fastlex diagnostic record layout mismatch")


class Token:
    __slots__ = (
        "batch",
        "kind",
        "flags",
        "start",
        "end",
        "char_start",
        "char_end",
    )

    def __init__(self, batch: TokenBatch, kind: TokenKind, flags: int,
                 start: int, end: int, char_start: int, char_end: int):
        self.batch = batch
        self.kind = kind
        self.flags = flags
        self.start = start
        self.end = end
        self.char_start = char_start
        self.char_end = char_end

    @property
    def kind_name(self) -> str:
        return _KIND_NAMES[int(self.kind)]

    @property
    def byte_range(self) -> tuple[int, int]:
        return (self.start, self.end)

    @property
    def char_range(self) -> tuple[int, int]:
        return (self.char_start, self.char_end)

    @property
    def raw_bytes(self) -> bytes:
        return self.batch.raw_bytes(self.start, self.end)

    @property
    def raw(self) -> str:
        return self.raw_bytes.decode("utf-8", "replace")

    @property
    def lexeme(self) -> str:
        return self.raw

    @property
    def value(self) -> str:
        if self.kind == TokenKind.STRING:
            return self.batch.decode_string(self.start, self.end, strict=False)
        return self.raw

    def decode(self, *, strict: bool = False) -> str:
        if self.kind != TokenKind.STRING:
            return self.raw
        return self.batch.decode_string(self.start, self.end, strict=strict)

    @property
    def incomplete(self) -> bool:
        return bool(self.flags & _INCOMPLETE_FLAGS)

    @property
    def valid(self) -> bool:
        return not bool(self.flags & _INVALID_FLAGS)

    def __repr__(self) -> str:
        text = self.raw
        if len(text) > 40:
            text = text[:37] + "..."
        flags = f", flags={self.flags:#x}" if self.flags else ""
        return (f"Token({self.kind_name}, {self.start}:{self.end}, "
                f"chars={self.char_start}:{self.char_end}, {text!r}{flags})")

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Token):
            return NotImplemented
        return (
            self.kind,
            self.flags,
            self.start,
            self.end,
            self.char_start,
            self.char_end,
        ) == (
            other.kind,
            other.flags,
            other.start,
            other.end,
            other.char_start,
            other.char_end,
        )

    def __hash__(self) -> int:
        return hash((self.kind, self.flags, self.start, self.end,
                     self.char_start, self.char_end))


class Diagnostic:
    __slots__ = ("code", "start", "end", "char_start", "char_end")

    def __init__(self, code: DiagnosticCode, start: int, end: int,
                 char_start: int, char_end: int):
        self.code = code
        self.start = start
        self.end = end
        self.char_start = char_start
        self.char_end = char_end

    @property
    def name(self) -> str:
        return _DIAGNOSTIC_NAMES[int(self.code)]

    @property
    def byte_range(self) -> tuple[int, int]:
        return (self.start, self.end)

    @property
    def char_range(self) -> tuple[int, int]:
        return (self.char_start, self.char_end)

    def __repr__(self) -> str:
        return (f"Diagnostic({self.name}, {self.start}:{self.end}, "
                f"chars={self.char_start}:{self.char_end})")

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Diagnostic):
            return NotImplemented
        return (self.code, self.start, self.end, self.char_start,
                self.char_end) == (other.code, other.start, other.end,
                                   other.char_start, other.char_end)

    def __hash__(self) -> int:
        return hash((self.code, self.start, self.end, self.char_start,
                     self.char_end))


class LexError(ValueError):
    """Raised when strict decoding rejects a malformed token."""


class TokenBatch(Sequence[Token]):
    __slots__ = (
        "_source",
        "_tokens",
        "_token_offset",
        "_token_count",
        "_diagnostics",
        "_diagnostic_offset",
        "_diagnostic_count",
    )

    def __init__(self, source: bytes, token_blob: bytes, token_offset: int,
                 token_count: int, diagnostic_blob: bytes,
                 diagnostic_offset: int, diagnostic_count: int):
        self._source = source
        self._tokens = memoryview(token_blob)
        self._token_offset = token_offset
        self._token_count = token_count
        self._diagnostics = memoryview(diagnostic_blob)
        self._diagnostic_offset = diagnostic_offset
        self._diagnostic_count = diagnostic_count

    @property
    def source(self) -> bytes:
        return self._source

    @property
    def source_text(self) -> str:
        return self._source.decode("utf-8", "replace")

    @property
    def byte_length(self) -> int:
        return len(self._source)

    def raw_bytes(self, start: int, end: int) -> bytes:
        return self._source[start:end]

    def decode_string(self, start: int, end: int, *, strict: bool) -> str:
        result = _native.decode_string(self.raw_bytes(start, end), strict=strict)
        if strict and not result.strict_ok:
            raise LexError(
                f"invalid JSON string literal at bytes {start}:{end}"
            )
        return result.text

    def record(self, index: int) -> tuple[int, int, int, int, int, int]:
        if index < 0:
            index += self._token_count
        if index < 0 or index >= self._token_count:
            raise IndexError("token index out of range")
        offset = (self._token_offset + index) * _TOKEN_STRUCT.size
        return _TOKEN_STRUCT.unpack_from(self._tokens, offset)

    def __len__(self) -> int:
        return self._token_count

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(self._token_count))]
        record = self.record(index)
        return Token(self, TokenKind(record[0]), record[1], record[2],
                     record[3], record[4], record[5])

    def __iter__(self) -> Iterator[Token]:
        for index in range(self._token_count):
            yield self[index]

    def tokens(self) -> list[Token]:
        return list(self)

    def diagnostics(self) -> list[Diagnostic]:
        result = []
        for index in range(self._diagnostic_count):
            offset = (self._diagnostic_offset + index) * _DIAGNOSTIC_STRUCT.size
            record = _DIAGNOSTIC_STRUCT.unpack_from(self._diagnostics, offset)
            result.append(Diagnostic(DiagnosticCode(record[0]), record[1],
                                      record[2], record[3], record[4]))
        return result

    def kinds(self) -> tuple[TokenKind, ...]:
        return tuple(self[i].kind for i in range(self._token_count))

    def byte_ranges(self) -> tuple[tuple[int, int], ...]:
        return tuple((self[i].start, self[i].end)
                     for i in range(self._token_count))

    def char_ranges(self) -> tuple[tuple[int, int], ...]:
        return tuple((self[i].char_start, self[i].char_end)
                     for i in range(self._token_count))

    def __repr__(self) -> str:
        return (f"TokenBatch(tokens={self._token_count}, "
                f"diagnostics={self._diagnostic_count}, "
                f"bytes={len(self._source)})")


def _as_inputs(values: Iterable[str | bytes | bytearray | memoryview]):
    if isinstance(values, (str, bytes, bytearray, memoryview)):
        return [values]
    return list(values)


def _encode_input(value: str | bytes | bytearray | memoryview) -> bytes:
    if isinstance(value, str):
        return value.encode("utf-8")
    if isinstance(value, bytes):
        return value
    if isinstance(value, (bytearray, memoryview)):
        return bytes(value)
    raise TypeError("inputs must be str, bytes, bytearray, or memoryview")


def scan_many(
    values: Iterable[str | bytes | bytearray | memoryview],
    *,
    include_whitespace: bool = False,
    include_eof: bool = False,
    collect_diagnostics: bool = True,
    validate_utf8: bool = True,
) -> list[TokenBatch]:
    """Scans a whole batch with one C++ call."""
    inputs = _as_inputs(values)
    encoded = [_encode_input(value) for value in inputs]
    views = _native.scan_batch(
        encoded,
        include_whitespace=include_whitespace,
        include_eof=include_eof,
        collect_diagnostics=collect_diagnostics,
        validate_utf8=validate_utf8,
    )
    token_size = _native.TOKEN_RECORD_SIZE
    diagnostic_size = _native.DIAGNOSTIC_RECORD_SIZE
    return [
        TokenBatch(
            source,
            token_view,
            0,
            len(token_view) // token_size,
            diagnostic_view,
            0,
            len(diagnostic_view) // diagnostic_size,
        )
        for source, (token_view, diagnostic_view, _input_bytes)
        in zip(encoded, views)
    ]


def scan(
    value: str | bytes | bytearray | memoryview,
    *,
    include_whitespace: bool = False,
    include_eof: bool = False,
    collect_diagnostics: bool = True,
    validate_utf8: bool = True,
) -> TokenBatch:
    return scan_many(
        [value],
        include_whitespace=include_whitespace,
        include_eof=include_eof,
        collect_diagnostics=collect_diagnostics,
        validate_utf8=validate_utf8,
    )[0]


def tokenize(
    value: str | bytes | bytearray | memoryview,
    *,
    include_whitespace: bool = False,
    include_eof: bool = False,
) -> list[Token]:
    return scan(
        value,
        include_whitespace=include_whitespace,
        include_eof=include_eof,
    ).tokens()


def tokenize_many(
    values: Iterable[str | bytes | bytearray | memoryview],
    *,
    include_whitespace: bool = False,
    include_eof: bool = False,
) -> list[list[Token]]:
    batches = scan_many(
        values,
        include_whitespace=include_whitespace,
        include_eof=include_eof,
    )
    return [batch.tokens() for batch in batches]


class Lexer:
    """Reusable option holder; every batch still crosses the C ABI once."""

    __slots__ = (
        "include_whitespace",
        "include_eof",
        "collect_diagnostics",
        "validate_utf8",
    )

    def __init__(
        self,
        *,
        include_whitespace: bool = False,
        include_eof: bool = False,
        collect_diagnostics: bool = True,
        validate_utf8: bool = True,
    ):
        self.include_whitespace = include_whitespace
        self.include_eof = include_eof
        self.collect_diagnostics = collect_diagnostics
        self.validate_utf8 = validate_utf8

    def scan(self, value) -> TokenBatch:
        return scan(
            value,
            include_whitespace=self.include_whitespace,
            include_eof=self.include_eof,
            collect_diagnostics=self.collect_diagnostics,
            validate_utf8=self.validate_utf8,
        )

    def scan_many(self, values) -> list[TokenBatch]:
        return scan_many(
            values,
            include_whitespace=self.include_whitespace,
            include_eof=self.include_eof,
            collect_diagnostics=self.collect_diagnostics,
            validate_utf8=self.validate_utf8,
        )

    def tokenize(self, value) -> list[Token]:
        return self.scan(value).tokens()

    def tokenize_many(self, values) -> list[list[Token]]:
        return [batch.tokens() for batch in self.scan_many(values)]


lex = tokenize
lex_many = tokenize_many

__all__ = [
    "Diagnostic",
    "DiagnosticCode",
    "LexError",
    "Lexer",
    "Token",
    "TokenBatch",
    "TokenFlag",
    "TokenKind",
    "lex",
    "lex_many",
    "scan",
    "scan_many",
    "tokenize",
    "tokenize_many",
]

