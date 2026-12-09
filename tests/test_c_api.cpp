#include "fastlex/c_api.h"

#include <cstdio>
#include <cstring>

namespace {

int failures = 0;

#define CHECK(condition, message)                                            \
  do {                                                                       \
    if (!(condition)) {                                                      \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, message); \
      ++failures;                                                            \
    }                                                                        \
  } while (false)

void test_copy_batch() {
  const char *texts[] = {"{}", "\"abc", "tru"};
  fastlex_input inputs[3];
  for (int i = 0; i < 3; ++i) {
    inputs[i].data = reinterpret_cast<const uint8_t *>(texts[i]);
    inputs[i].length = std::strlen(texts[i]);
  }
  fastlex_scan_options options = {0, 0, 1, 1};
  fastlex_batch_output output{};
  char error[256] = {};
  const int status =
      fastlex_scan_batch(inputs, 3, &options, &output, error, sizeof(error));
  CHECK(status == 0, "copy batch status");
  CHECK(output.result_count == 3, "copy batch result count");
  CHECK(output.token_count == 4, "copy batch token count");
  CHECK(output.results[0].token_count == 2, "copy first token count");
  CHECK(output.results[1].token_count == 1, "copy second token count");
  CHECK(output.results[2].token_count == 1, "copy third token count");
  CHECK(output.tokens[0].kind == FASTLEX_OBJECT_START, "copy first kind");
  CHECK(output.tokens[0].end == 1, "copy first range");
  CHECK(output.tokens[2].kind == FASTLEX_STRING, "copy string kind");
  CHECK(output.tokens[2].end == 4, "copy string end");
  CHECK(output.tokens[2].flags != 0, "copy truncated flag");
  CHECK(output.tokens[3].kind == FASTLEX_TRUE, "copy keyword kind");
  fastlex_free_batch(&output);
  CHECK(output.results == nullptr, "copy batch freed");
}

void test_view_batch() {
  const char *texts[] = {R"({"x":"\u4f60"})", "\xff"};
  fastlex_input inputs[2];
  for (int i = 0; i < 2; ++i) {
    inputs[i].data = reinterpret_cast<const uint8_t *>(texts[i]);
    inputs[i].length = std::strlen(texts[i]);
  }
  fastlex_scan_options options = {0, 0, 1, 1};
  fastlex_view_output output{};
  char error[256] = {};
  const int status = fastlex_scan_batch_view(inputs, 2, &options, &output,
                                             error, sizeof(error));
  CHECK(status == 0, "view batch status");
  CHECK(output.result_count == 2, "view result count");
  CHECK(output.owner != nullptr, "view owner");
  CHECK(output.results[0].token_count == 5, "view first token count");
  CHECK(output.results[0].tokens[3].kind == FASTLEX_STRING,
        "view first string kind");
  CHECK(output.results[0].tokens[3].end == 13, "view first string end");
  CHECK(output.results[1].token_count == 1, "view invalid token count");
  CHECK(output.results[1].diagnostic_count == 1, "view diagnostic count");
  fastlex_free_batch_view(&output);
  CHECK(output.results == nullptr && output.owner == nullptr,
        "view batch freed");
}

void test_string_decode() {
  const char raw[] = R"("\u4f60\n")";
  uint8_t out[32] = {};
  uint32_t length = 0;
  uint16_t flags = 0;
  const int status = fastlex_decode_string(
      reinterpret_cast<const uint8_t *>(raw), sizeof(raw) - 1, 1, out,
      sizeof(out), &length, &flags);
  CHECK(status == 0, "decode status");
  CHECK(flags == 0, "decode flags");
  CHECK(length == 4, "decode length");
  CHECK(std::memcmp(out, "\xE4\xBD\xA0\n", 4) == 0, "decode bytes");
}

} // namespace

int main() {
  test_copy_batch();
  test_view_batch();
  test_string_decode();
  if (failures == 0) {
    std::printf("all fastlex C ABI tests passed\n");
    return 0;
  }
  std::fprintf(stderr, "%d test(s) failed\n", failures);
  return 1;
}
