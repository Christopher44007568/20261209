#include "fastlex/fastlex.h"

#include "utf8.h"

#include <algorithm>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace fastlex {

const char *token_kind_name(TokenKind kind) noexcept {
  switch (kind) {
  case TokenKind::Invalid:
    return "invalid";
  case TokenKind::Whitespace:
    return "whitespace";
  case TokenKind::String:
    return "string";
  case TokenKind::Number:
    return "number";
  case TokenKind::True:
    return "true";
  case TokenKind::False:
    return "false";
  case TokenKind::Null:
    return "null";
  case TokenKind::ObjectStart:
    return "object_start";
  case TokenKind::ObjectEnd:
    return "object_end";
  case TokenKind::ArrayStart:
    return "array_start";
  case TokenKind::ArrayEnd:
    return "array_end";
  case TokenKind::Colon:
    return "colon";
  case TokenKind::Comma:
    return "comma";
  case TokenKind::EndOfInput:
    return "eof";
  }
  return "invalid";
}

const char *diagnostic_name(DiagnosticCode code) noexcept {
  switch (code) {
  case DiagnosticCode::InvalidCharacter:
    return "invalid_character";
  case DiagnosticCode::InvalidUtf8:
    return "invalid_utf8";
  case DiagnosticCode::UnterminatedString:
    return "unterminated_string";
  case DiagnosticCode::InvalidEscape:
    return "invalid_escape";
  case DiagnosticCode::InvalidUnicodeEscape:
    return "invalid_unicode_escape";
  case DiagnosticCode::LoneSurrogate:
    return "lone_surrogate";
  case DiagnosticCode::ControlCharacter:
    return "control_character";
  case DiagnosticCode::InvalidNumber:
    return "invalid_number";
  }
  return "invalid_character";
}

namespace {

int hex_digit(unsigned char c) noexcept {
  if (c >= '0' && c <= '9') {
    return c - '0';
  }
  if (c >= 'a' && c <= 'f') {
    return c - 'a' + 10;
  }
  if (c >= 'A' && c <= 'F') {
    return c - 'A' + 10;
  }
  return -1;
}

class Scanner {
public:
  Scanner(std::string_view input, const Options &options, ScanResult &result)
      : input_(input), options_(options), result_(result) {
    const std::size_t hinted = std::min<std::size_t>(input.size() / 3 + 1,
                                                     1u << 26);
    result_.tokens.reserve(hinted);
    result_.diagnostics.reserve(std::min<std::size_t>(hinted / 16 + 1, 4096));
  }

  void run() {
    while (pos_ < input_.size()) {
      const unsigned char c = byte(pos_);
      switch (c) {
      case '{':
        single(TokenKind::ObjectStart);
        break;
      case '}':
        single(TokenKind::ObjectEnd);
        break;
      case '[':
        single(TokenKind::ArrayStart);
        break;
      case ']':
        single(TokenKind::ArrayEnd);
        break;
      case ':':
        single(TokenKind::Colon);
        break;
      case ',':
        single(TokenKind::Comma);
        break;
      case '"':
        scan_string();
        break;
      case ' ':
      case '\t':
      case '\n':
      case '\r':
        scan_whitespace();
        break;
      case '-':
      case '0':
      case '1':
      case '2':
      case '3':
      case '4':
      case '5':
      case '6':
      case '7':
      case '8':
      case '9':
        scan_number();
        break;
      case 't':
      case 'f':
      case 'n':
        scan_keyword();
        break;
      default:
        scan_invalid();
        break;
      }
    }
    if (options_.include_eof) {
      begin_token();
      push_token(TokenKind::EndOfInput, FlagNone);
    }
    result_.bytes_scanned = input_.size();
  }

private:
  inline unsigned char byte(std::size_t at) const noexcept {
    return static_cast<unsigned char>(input_[at]);
  }

  void diagnostic(DiagnosticCode code, std::size_t begin, std::size_t end,
                  std::uint64_t char_begin, std::uint64_t char_end) {
    if (!options_.collect_diagnostics) {
      return;
    }
    Diagnostic d;
    d.code = code;
    d.start = static_cast<std::uint32_t>(begin);
    d.end = static_cast<std::uint32_t>(end);
    d.char_start = static_cast<std::uint32_t>(char_begin);
    d.char_end = static_cast<std::uint32_t>(char_end);
    result_.diagnostics.push_back(d);
  }

  void push_token(TokenKind kind, std::uint16_t flags) {
    Token token;
    token.kind = kind;
    token.flags = flags;
    token.start = static_cast<std::uint32_t>(token_start_);
    token.end = static_cast<std::uint32_t>(pos_);
    token.char_start = static_cast<std::uint32_t>(token_char_start_);
    token.char_end = static_cast<std::uint32_t>(char_pos_);
    result_.tokens.push_back(token);
  }

  void begin_token() noexcept {
    token_start_ = pos_;
    token_char_start_ = char_pos_;
  }

  void single(TokenKind kind) {
    begin_token();
    pos_ += 1;
    char_pos_ += 1;
    push_token(kind, FlagNone);
  }

  void scan_whitespace() {
    begin_token();
    while (pos_ < input_.size()) {
      const unsigned char c = byte(pos_);
      if (c != ' ' && c != '\t' && c != '\n' && c != '\r') {
        break;
      }
      ++pos_;
      ++char_pos_;
    }
    if (options_.include_whitespace) {
      push_token(TokenKind::Whitespace, FlagNone);
    }
  }

  void scan_invalid() {
    begin_token();
    const unsigned char c = byte(pos_);
    std::uint16_t flags = FlagNone;
    if (c < 0x80u) {
      ++pos_;
      ++char_pos_;
      diagnostic(DiagnosticCode::InvalidCharacter, token_start_, pos_,
                 token_char_start_, char_pos_);
    } else {
      const Utf8Step step = utf8_step(input_, pos_);
      const bool valid_utf8 = step.valid;
      pos_ += step.length;
      char_pos_ += 1;
      if (!valid_utf8 && options_.validate_utf8) {
        flags |= FlagInvalidUtf8;
        diagnostic(DiagnosticCode::InvalidUtf8, token_start_, pos_,
                   token_char_start_, char_pos_);
      } else {
        diagnostic(DiagnosticCode::InvalidCharacter, token_start_, pos_,
                   token_char_start_, char_pos_);
      }
    }
    push_token(TokenKind::Invalid, flags);
  }

  bool letters_until(std::size_t at, std::size_t *end) const noexcept {
    std::size_t p = at;
    while (p < input_.size()) {
      const unsigned char c = byte(p);
      if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z')) {
        ++p;
      } else {
        break;
      }
    }
    *end = p;
    return p > at;
  }

  void scan_keyword() {
    begin_token();
    const unsigned char first = byte(pos_);
    std::string_view expected;
    TokenKind kind = TokenKind::Invalid;
    if (first == 't') {
      expected = "true";
      kind = TokenKind::True;
    } else if (first == 'f') {
      expected = "false";
      kind = TokenKind::False;
    } else {
      expected = "null";
      kind = TokenKind::Null;
    }

    const std::size_t available = input_.size() - pos_;
    const std::size_t compared = std::min(available, expected.size());
    bool matches = true;
    for (std::size_t i = 0; i < compared; ++i) {
      if (input_[pos_ + i] != expected[i]) {
        matches = false;
        break;
      }
    }
    if (matches && available >= expected.size()) {
      pos_ += expected.size();
      char_pos_ += expected.size();
      push_token(kind, FlagNone);
      return;
    }
    if (matches && available < expected.size()) {
      pos_ = input_.size();
      char_pos_ += available;
      push_token(kind, FlagIncomplete);
      return;
    }

    std::size_t word_end = pos_;
    letters_until(pos_, &word_end);
    if (word_end == pos_) {
      word_end = pos_ + 1;
    }
    pos_ = word_end;
    char_pos_ += word_end - token_start_;
    diagnostic(DiagnosticCode::InvalidCharacter, token_start_, pos_,
               token_char_start_, char_pos_);
    push_token(TokenKind::Invalid, FlagInvalidKeyword);
  }

  static bool digit(unsigned char c) noexcept {
    return c >= '0' && c <= '9';
  }

  // at points just after \u. Consumes up to four hexadecimal bytes.
  std::size_t consume_hex4(std::size_t at, std::uint16_t *value) const noexcept {
    std::uint16_t parsed = 0;
    std::size_t count = 0;
    while (count < 4 && at + count < input_.size()) {
      const int digit_value = hex_digit(byte(at + count));
      if (digit_value < 0) {
        break;
      }
      parsed = static_cast<std::uint16_t>((parsed << 4) |
                                          static_cast<std::uint16_t>(digit_value));
      ++count;
    }
    *value = parsed;
    return count;
  }

  void scan_escape(std::uint16_t &flags) {
    const std::size_t escape_start = pos_;
    const std::uint64_t escape_char_start = char_pos_;
    if (pos_ + 1 >= input_.size()) {
      ++pos_;
      ++char_pos_;
      flags |= FlagInvalidEscape | FlagIncomplete;
      diagnostic(DiagnosticCode::InvalidEscape, escape_start, pos_,
                 escape_char_start, char_pos_);
      return;
    }

    const unsigned char escaped = byte(pos_ + 1);
    if (escaped == '"' || escaped == '\\' || escaped == '/' ||
        escaped == 'b' || escaped == 'f' || escaped == 'n' ||
        escaped == 'r' || escaped == 't') {
      pos_ += 2;
      char_pos_ += 2;
      return;
    }
    if (escaped != 'u') {
      pos_ += 2;
      char_pos_ += 2;
      flags |= FlagInvalidEscape;
      diagnostic(DiagnosticCode::InvalidEscape, escape_start, pos_,
                 escape_char_start, char_pos_);
      return;
    }

    pos_ += 2;
    char_pos_ += 2;
    std::uint16_t codepoint = 0;
    const std::size_t consumed = consume_hex4(pos_, &codepoint);
    if (consumed < 4) {
      pos_ += consumed;
      char_pos_ += consumed;
      flags |= FlagInvalidUnicode;
      if (pos_ == input_.size()) {
        flags |= FlagIncomplete;
      }
      diagnostic(DiagnosticCode::InvalidUnicodeEscape, escape_start, pos_,
                 escape_char_start, char_pos_);
      return;
    }
    pos_ += 4;
    char_pos_ += 4;

    if (codepoint >= 0xD800u && codepoint <= 0xDBFFu) {
      if (pos_ == input_.size()) {
        flags |= FlagInvalidUnicode | FlagIncomplete;
        diagnostic(DiagnosticCode::LoneSurrogate, escape_start, pos_,
                   escape_char_start, char_pos_);
        return;
      }
      if (byte(pos_) != '\\') {
        flags |= FlagInvalidUnicode;
        diagnostic(DiagnosticCode::LoneSurrogate, escape_start, pos_,
                   escape_char_start, char_pos_);
        return;
      }
      if (pos_ + 1 >= input_.size()) {
        flags |= FlagInvalidUnicode | FlagIncomplete;
        diagnostic(DiagnosticCode::LoneSurrogate, escape_start, pos_,
                   escape_char_start, char_pos_);
        return;
      }
      if (byte(pos_ + 1) != 'u') {
        flags |= FlagInvalidUnicode;
        diagnostic(DiagnosticCode::LoneSurrogate, escape_start, pos_,
                   escape_char_start, char_pos_);
        return;
      }
      const std::size_t pair_start = pos_;
      const std::uint64_t pair_char_start = char_pos_;
      pos_ += 2;
      char_pos_ += 2;
      std::uint16_t low = 0;
      const std::size_t low_consumed = consume_hex4(pos_, &low);
      if (low_consumed < 4) {
        pos_ += low_consumed;
        char_pos_ += low_consumed;
        flags |= FlagInvalidUnicode;
        if (pos_ == input_.size()) {
          flags |= FlagIncomplete;
        }
        diagnostic(DiagnosticCode::InvalidUnicodeEscape, pair_start, pos_,
                   pair_char_start, char_pos_);
        return;
      }
      pos_ += 4;
      char_pos_ += 4;
      if (low < 0xDC00u || low > 0xDFFFu) {
        flags |= FlagInvalidUnicode;
        diagnostic(DiagnosticCode::LoneSurrogate, pair_start, pos_,
                   pair_char_start, char_pos_);
      }
      return;
    }
    if (codepoint >= 0xDC00u && codepoint <= 0xDFFFu) {
      flags |= FlagInvalidUnicode;
      diagnostic(DiagnosticCode::LoneSurrogate, escape_start, pos_,
                 escape_char_start, char_pos_);
    }
  }

  void scan_string() {
    begin_token();
    ++pos_;
    ++char_pos_;
    std::uint16_t flags = FlagNone;

    while (pos_ < input_.size()) {
      const unsigned char c = byte(pos_);
      if (c == '"') {
        ++pos_;
        ++char_pos_;
        push_token(TokenKind::String, flags);
        return;
      }
      if (c == '\\') {
        scan_escape(flags);
        continue;
      }
      if (c < 0x20u) {
        const std::size_t begin = pos_;
        const std::uint64_t char_begin = char_pos_;
        ++pos_;
        ++char_pos_;
        flags |= FlagControlCharacter;
        diagnostic(DiagnosticCode::ControlCharacter, begin, pos_, char_begin,
                   char_pos_);
        continue;
      }
      if (c < 0x80u) {
        ++pos_;
        ++char_pos_;
        continue;
      }
      const std::size_t begin = pos_;
      const std::uint64_t char_begin = char_pos_;
      const Utf8Step step = utf8_step(input_, pos_);
      pos_ += step.length;
      ++char_pos_;
      if (!step.valid && options_.validate_utf8) {
        flags |= FlagInvalidUtf8;
        diagnostic(DiagnosticCode::InvalidUtf8, begin, pos_, char_begin,
                   char_pos_);
      }
    }

    flags |= FlagUnterminated | FlagIncomplete;
    diagnostic(DiagnosticCode::UnterminatedString, token_start_, pos_,
               token_char_start_, char_pos_);
    push_token(TokenKind::String, flags);
  }

  void scan_number() {
    begin_token();
    bool invalid = false;
    bool incomplete = false;

    if (byte(pos_) == '-') {
      ++pos_;
      ++char_pos_;
      if (pos_ == input_.size()) {
        incomplete = true;
        invalid = true;
      }
    }

    if (!incomplete) {
      if (byte(pos_) == '0') {
        ++pos_;
        ++char_pos_;
        if (pos_ < input_.size() && digit(byte(pos_))) {
          invalid = true;
        }
        while (pos_ < input_.size() && digit(byte(pos_))) {
          ++pos_;
          ++char_pos_;
        }
      } else if (byte(pos_) >= '1' && byte(pos_) <= '9') {
        while (pos_ < input_.size() && digit(byte(pos_))) {
          ++pos_;
          ++char_pos_;
        }
      } else {
        invalid = true;
      }
    }

    if (!incomplete && pos_ < input_.size() && byte(pos_) == '.') {
      ++pos_;
      ++char_pos_;
      const std::size_t fraction_begin = pos_;
      while (pos_ < input_.size() && digit(byte(pos_))) {
        ++pos_;
        ++char_pos_;
      }
      if (pos_ == fraction_begin) {
        invalid = true;
        incomplete = pos_ == input_.size();
      }
    }

    if (!incomplete && pos_ < input_.size() &&
        (byte(pos_) == 'e' || byte(pos_) == 'E')) {
      ++pos_;
      ++char_pos_;
      if (pos_ < input_.size() &&
          (byte(pos_) == '+' || byte(pos_) == '-')) {
        ++pos_;
        ++char_pos_;
      }
      const std::size_t exponent_begin = pos_;
      while (pos_ < input_.size() && digit(byte(pos_))) {
        ++pos_;
        ++char_pos_;
      }
      if (pos_ == exponent_begin) {
        invalid = true;
        incomplete = pos_ == input_.size();
      }
    }

    std::uint16_t flags = FlagNone;
    if (invalid) {
      flags |= FlagInvalidNumber;
    }
    if (incomplete) {
      flags |= FlagIncomplete;
      flags |= FlagInvalidNumber;
    }
    if (flags != FlagNone) {
      diagnostic(DiagnosticCode::InvalidNumber, token_start_, pos_,
                 token_char_start_, char_pos_);
    }
    push_token(TokenKind::Number, flags);
  }

  std::string_view input_;
  const Options &options_;
  ScanResult &result_;
  std::size_t pos_ = 0;
  std::uint64_t char_pos_ = 0;
  std::size_t token_start_ = 0;
  std::uint64_t token_char_start_ = 0;
};

} // namespace

void scan(std::string_view input, const Options &options, ScanResult &result) {
  if (input.size() > std::numeric_limits<std::uint32_t>::max()) {
    throw std::length_error("fastlex input exceeds the 32-bit offset limit");
  }
  result.tokens.clear();
  result.diagnostics.clear();
  result.bytes_scanned = 0;
  Scanner scanner(input, options, result);
  scanner.run();
}

void scan_batch(const std::string_view *inputs, std::size_t count,
                const Options &options, std::vector<ScanResult> &results) {
  if (count > 0 && inputs == nullptr) {
    throw std::invalid_argument("scan_batch inputs must not be null");
  }
  results.resize(count);
  for (std::size_t i = 0; i < count; ++i) {
    scan(inputs[i], options, results[i]);
  }
}

bool decode_string(std::string_view raw, bool strict, std::string &out,
                   std::uint16_t *flags) {
  out.clear();
  if (raw.empty()) {
    if (flags != nullptr) {
      *flags = FlagIncomplete | FlagUnterminated;
    }
    return !strict;
  }

  std::uint16_t detected = FlagNone;
  std::size_t pos = raw.front() == '"' ? 1 : 0;
  bool closed = false;
  while (pos < raw.size()) {
    const unsigned char c = static_cast<unsigned char>(raw[pos]);
    if (c == '"') {
      closed = true;
      ++pos;
      break;
    }
    if (c == '\\') {
      if (pos + 1 >= raw.size()) {
        detected |= FlagInvalidEscape | FlagIncomplete;
        out.push_back('\\');
        ++pos;
        break;
      }
      const unsigned char e = static_cast<unsigned char>(raw[pos + 1]);
      switch (e) {
      case '"':
      case '\\':
      case '/':
        out.push_back(static_cast<char>(e));
        pos += 2;
        continue;
      case 'b':
        out.push_back('\b');
        pos += 2;
        continue;
      case 'f':
        out.push_back('\f');
        pos += 2;
        continue;
      case 'n':
        out.push_back('\n');
        pos += 2;
        continue;
      case 'r':
        out.push_back('\r');
        pos += 2;
        continue;
      case 't':
        out.push_back('\t');
        pos += 2;
        continue;
      case 'u':
        break;
      default:
        detected |= FlagInvalidEscape;
        out.push_back('\\');
        out.push_back(static_cast<char>(e));
        pos += 2;
        continue;
      }

      auto parse_hex4 = [&](std::size_t at, std::uint16_t *value) {
        std::uint16_t parsed = 0;
        std::size_t used = 0;
        while (used < 4 && at + used < raw.size()) {
          const int hv = hex_digit(static_cast<unsigned char>(raw[at + used]));
          if (hv < 0) {
            break;
          }
          parsed = static_cast<std::uint16_t>(
              (parsed << 4) | static_cast<std::uint16_t>(hv));
          ++used;
        }
        *value = parsed;
        return used;
      };

      std::uint16_t cp = 0;
      const std::size_t used = parse_hex4(pos + 2, &cp);
      if (used < 4) {
        detected |= FlagInvalidUnicode;
        if (pos + 2 + used >= raw.size()) {
          detected |= FlagIncomplete;
        }
        out.append(raw.data() + pos, std::min<std::size_t>(2 + used,
                                                           raw.size() - pos));
        pos += 2 + used;
        continue;
      }
      pos += 6;
      if (cp >= 0xD800u && cp <= 0xDBFFu) {
        std::uint16_t low = 0;
        bool paired = false;
        if (pos + 1 < raw.size() && raw[pos] == '\\' && raw[pos + 1] == 'u') {
          const std::size_t low_used = parse_hex4(pos + 2, &low);
          if (low_used == 4 && low >= 0xDC00u && low <= 0xDFFFu) {
            paired = true;
            pos += 6;
          } else if (low_used < 4) {
            detected |= FlagInvalidUnicode;
            if (pos + 2 + low_used >= raw.size()) {
              detected |= FlagIncomplete;
            }
            pos += 2 + low_used;
          } else {
            pos += 6;
          }
        }
        if (paired) {
          const std::uint32_t combined =
              0x10000u + ((static_cast<std::uint32_t>(cp) - 0xD800u) << 10) +
              (static_cast<std::uint32_t>(low) - 0xDC00u);
          append_utf8(combined, out);
        } else {
          detected |= FlagInvalidUnicode;
          append_utf8(0xFFFD, out);
        }
        continue;
      }
      if (cp >= 0xDC00u && cp <= 0xDFFFu) {
        detected |= FlagInvalidUnicode;
        append_utf8(0xFFFD, out);
      } else {
        append_utf8(cp, out);
      }
      continue;
    }
    if (c < 0x20u) {
      detected |= FlagControlCharacter;
      out.push_back(static_cast<char>(c));
      ++pos;
      continue;
    }
    if (c < 0x80u) {
      out.push_back(static_cast<char>(c));
      ++pos;
      continue;
    }
    const Utf8Step step = utf8_step(raw, pos);
    if (!step.valid) {
      detected |= FlagInvalidUtf8;
      append_utf8(0xFFFD, out);
    } else {
      out.append(raw.data() + pos, step.length);
    }
    pos += step.length;
  }

  if (!closed) {
    detected |= FlagUnterminated | FlagIncomplete;
  }
  if (flags != nullptr) {
    *flags = detected;
  }
  return !strict || detected == FlagNone;
}

} // namespace fastlex
