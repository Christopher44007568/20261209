#ifndef FASTLEX_FASTLEX_H
#define FASTLEX_FASTLEX_H

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace fastlex {

enum class TokenKind : std::uint8_t {
  Invalid = 0,
  Whitespace,
  String,
  Number,
  True,
  False,
  Null,
  ObjectStart,
  ObjectEnd,
  ArrayStart,
  ArrayEnd,
  Colon,
  Comma,
  EndOfInput,
};

enum TokenFlag : std::uint16_t {
  FlagNone = 0,
  FlagIncomplete = 1u << 0,
  FlagUnterminated = 1u << 1,
  FlagInvalidEscape = 1u << 2,
  FlagInvalidUnicode = 1u << 3,
  FlagInvalidUtf8 = 1u << 4,
  FlagInvalidNumber = 1u << 5,
  FlagControlCharacter = 1u << 6,
  FlagInvalidKeyword = 1u << 7,
};

enum class DiagnosticCode : std::uint8_t {
  InvalidCharacter = 0,
  InvalidUtf8,
  UnterminatedString,
  InvalidEscape,
  InvalidUnicodeEscape,
  LoneSurrogate,
  ControlCharacter,
  InvalidNumber,
};

struct Token {
  TokenKind kind = TokenKind::Invalid;
  std::uint8_t reserved = 0;
  std::uint16_t flags = FlagNone;
  std::uint32_t start = 0;
  std::uint32_t end = 0;
  std::uint32_t char_start = 0;
  std::uint32_t char_end = 0;
};

struct Diagnostic {
  DiagnosticCode code = DiagnosticCode::InvalidCharacter;
  std::uint8_t reserved[3] = {};
  std::uint32_t start = 0;
  std::uint32_t end = 0;
  std::uint32_t char_start = 0;
  std::uint32_t char_end = 0;
};

struct Options {
  bool include_whitespace = false;
  bool include_eof = false;
  bool collect_diagnostics = true;
  bool validate_utf8 = true;
};

struct ScanResult {
  std::vector<Token> tokens;
  std::vector<Diagnostic> diagnostics;
  std::uint64_t bytes_scanned = 0;
};

const char *token_kind_name(TokenKind kind) noexcept;
const char *diagnostic_name(DiagnosticCode code) noexcept;

// Scans one JSON document as a token stream. The scanner is lexical only: it
// does not validate object/array grammar or require a single top-level value.
void scan(std::string_view input, const Options &options, ScanResult &result);

// One C++ call for a batch. Results are indexed exactly like inputs.
void scan_batch(const std::string_view *inputs, std::size_t count,
                const Options &options, std::vector<ScanResult> &results);

// Decodes the JSON string literal in raw. The result is best effort when
// strict is false: malformed escapes are retained and lone surrogates become
// U+FFFD. Unterminated strings decode their available content.
bool decode_string(std::string_view raw, bool strict, std::string &out,
                   std::uint16_t *flags = nullptr);

} // namespace fastlex

#endif
