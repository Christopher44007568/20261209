#include "fastlex/fastlex.h"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace {

int failures = 0;

#define CHECK(condition, message)                                            \
  do {                                                                       \
    if (!(condition)) {                                                      \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, message); \
      ++failures;                                                            \
    }                                                                        \
  } while (false)

fastlex::ScanResult scan_text(std::string_view text) {
  fastlex::Options options;
  fastlex::ScanResult result;
  fastlex::scan(text, options, result);
  return result;
}

void test_basic_tokens() {
  const auto r = scan_text(R"({"a":[1,true,null]})");
  const std::vector<std::pair<fastlex::TokenKind, std::pair<int, int>>> want = {
      {fastlex::TokenKind::ObjectStart, {0, 1}},
      {fastlex::TokenKind::String, {1, 4}},
      {fastlex::TokenKind::Colon, {4, 5}},
      {fastlex::TokenKind::ArrayStart, {5, 6}},
      {fastlex::TokenKind::Number, {6, 7}},
      {fastlex::TokenKind::Comma, {7, 8}},
      {fastlex::TokenKind::True, {8, 12}},
      {fastlex::TokenKind::Comma, {12, 13}},
      {fastlex::TokenKind::Null, {13, 17}},
      {fastlex::TokenKind::ArrayEnd, {17, 18}},
      {fastlex::TokenKind::ObjectEnd, {18, 19}},
  };
  CHECK(r.tokens.size() == want.size(), "basic token count");
  for (std::size_t i = 0; i < want.size() && i < r.tokens.size(); ++i) {
    CHECK(r.tokens[i].kind == want[i].first, "basic token kind");
    CHECK(r.tokens[i].start == want[i].second.first, "basic token start");
    CHECK(r.tokens[i].end == want[i].second.second, "basic token end");
    CHECK(r.tokens[i].char_start == want[i].second.first,
          "basic char start");
    CHECK(r.tokens[i].char_end == want[i].second.second, "basic char end");
  }
}

void test_string_decode() {
  std::string out;
  std::uint16_t flags = 0;
  CHECK(fastlex::decode_string(R"("\u4f60")", true, out, &flags),
        "decode basic unicode escape");
  CHECK(out == "\xE4\xBD\xA0", "decoded unicode value");
  CHECK(flags == 0, "valid decode flags");

  CHECK(fastlex::decode_string(R"("\uD83D\uDE00")", true, out, &flags),
        "decode surrogate pair");
  CHECK(out == "\xF0\x9F\x98\x80", "surrogate pair value");

  CHECK(fastlex::decode_string(R"("a\n\t\"\\\/")", true, out, &flags),
        "decode simple escapes");
  CHECK(out == "a\n\t\"\\/", "simple escape value");

  CHECK(!fastlex::decode_string(R"("\uD800")", true, out, &flags),
        "strict lone surrogate rejected");
  CHECK(fastlex::decode_string(R"("\uD800")", false, out, &flags),
        "best-effort lone surrogate accepted");
  CHECK(flags & fastlex::FlagInvalidUnicode, "lone surrogate flag");
}

void test_unicode_ranges() {
  const std::string literal = "\"\xE4\xBD\xA0\"";
  const auto r = scan_text(literal);
  CHECK(r.tokens.size() == 1, "literal unicode token count");
  CHECK(r.tokens[0].kind == fastlex::TokenKind::String, "literal unicode kind");
  CHECK(r.tokens[0].start == 0 && r.tokens[0].end == 5,
        "literal unicode byte range");
  CHECK(r.tokens[0].char_start == 0 && r.tokens[0].char_end == 3,
        "literal unicode char range");

  const auto escaped = scan_text(R"("\u4f60")");
  CHECK(escaped.tokens.size() == 1, "escaped unicode token count");
  CHECK(escaped.tokens[0].kind == fastlex::TokenKind::String,
        "escaped unicode kind");
  CHECK(escaped.tokens[0].start == 0 && escaped.tokens[0].end == 8,
        "escaped unicode byte range");
  CHECK(escaped.tokens[0].char_start == 0 && escaped.tokens[0].char_end == 8,
        "escaped unicode raw char range");
}

void test_truncation() {
  const auto incomplete = scan_text("\"abc");
  CHECK(incomplete.tokens.size() == 1, "truncated string token count");
  CHECK(incomplete.tokens[0].end == 4, "truncated string byte end");
  CHECK(incomplete.tokens[0].char_end == 4, "truncated string char end");
  CHECK(incomplete.tokens[0].flags &
            (fastlex::FlagIncomplete | fastlex::FlagUnterminated),
        "truncated string flags");

  const auto escape = scan_text("\"\\u12");
  CHECK(escape.tokens.size() == 1, "truncated escape token count");
  CHECK(escape.tokens[0].end == 5, "truncated escape byte end");
  CHECK(escape.tokens[0].flags & fastlex::FlagInvalidUnicode,
        "truncated escape unicode flag");

  const auto keyword = scan_text("tru");
  CHECK(keyword.tokens.size() == 1, "truncated keyword count");
  CHECK(keyword.tokens[0].kind == fastlex::TokenKind::True,
        "truncated keyword keeps kind");
  CHECK(keyword.tokens[0].flags & fastlex::FlagIncomplete,
        "truncated keyword flag");

  const auto number = scan_text("1e-");
  CHECK(number.tokens.size() == 1, "truncated number count");
  CHECK(number.tokens[0].kind == fastlex::TokenKind::Number,
        "truncated number kind");
  CHECK(number.tokens[0].flags &
            (fastlex::FlagInvalidNumber | fastlex::FlagIncomplete),
        "truncated number flags");
}

void test_invalid_inputs() {
  const auto controls = scan_text("\"a\nb\"");
  CHECK(controls.tokens.size() == 1, "control string count");
  CHECK(controls.tokens[0].flags & fastlex::FlagControlCharacter,
        "control string flag");
  CHECK(controls.diagnostics.size() == 1, "control diagnostic");

  const auto escape = scan_text(R"("\q")");
  CHECK(escape.tokens[0].flags & fastlex::FlagInvalidEscape,
        "invalid escape flag");

  const std::string bad_utf8 = "\"\xFF\"";
  const auto utf8_result = scan_text(bad_utf8);
  CHECK(utf8_result.tokens[0].flags & fastlex::FlagInvalidUtf8,
        "invalid utf8 flag");
  CHECK(utf8_result.tokens[0].char_end == 3,
        "invalid utf8 counts replacement");
}

void test_options_and_batch() {
  fastlex::Options options;
  options.include_whitespace = true;
  options.include_eof = true;
  fastlex::ScanResult result;
  fastlex::scan(" \t{}", options, result);
  CHECK(result.tokens.size() == 4, "whitespace and eof count");
  CHECK(result.tokens[0].kind == fastlex::TokenKind::Whitespace,
        "whitespace token");
  CHECK(result.tokens.back().kind == fastlex::TokenKind::EndOfInput,
        "eof token");

  const std::string a = R"({"x":"\u4f60"})";
  const std::string b = "\"abc";
  const std::string_view inputs[] = {a, b};
  std::vector<fastlex::ScanResult> batch;
  fastlex::scan_batch(inputs, 2, options, batch);
  CHECK(batch.size() == 2, "batch result count");
  fastlex::ScanResult single_a;
  fastlex::scan(a, options, single_a);
  CHECK(batch[0].tokens.size() == single_a.tokens.size(),
        "batch/single token count");
  for (std::size_t i = 0; i < single_a.tokens.size(); ++i) {
    CHECK(batch[0].tokens[i].kind == single_a.tokens[i].kind,
          "batch/single kind");
    CHECK(batch[0].tokens[i].start == single_a.tokens[i].start,
          "batch/single start");
    CHECK(batch[0].tokens[i].end == single_a.tokens[i].end,
          "batch/single end");
  }
}

} // namespace

int main() {
  test_basic_tokens();
  test_string_decode();
  test_unicode_ranges();
  test_truncation();
  test_invalid_inputs();
  test_options_and_batch();
  if (failures == 0) {
    std::printf("all fastlex tests passed\n");
    return 0;
  }
  std::fprintf(stderr, "%d test(s) failed\n", failures);
  return 1;
}
