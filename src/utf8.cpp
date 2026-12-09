#include "utf8.h"

namespace fastlex {

namespace {

inline bool continuation(unsigned char value) noexcept {
  return (value & 0xC0u) == 0x80u;
}

} // namespace

Utf8Step utf8_step(std::string_view input, std::size_t pos) noexcept {
  const auto *bytes =
      reinterpret_cast<const unsigned char *>(input.data() + pos);
  const unsigned char b0 = bytes[0];
  if (b0 < 0x80u) {
    return {1, b0, true};
  }
  if (b0 < 0xC2u) {
    return {1, 0xFFFDu, false};
  }
  if (b0 < 0xE0u) {
    if (pos + 1 >= input.size() || !continuation(bytes[1])) {
      return {1, 0xFFFDu, false};
    }
    return {2, ((b0 & 0x1Fu) << 6) | (bytes[1] & 0x3Fu), true};
  }
  if (b0 < 0xF0u) {
    if (pos + 2 >= input.size() || !continuation(bytes[1]) ||
        !continuation(bytes[2])) {
      return {1, 0xFFFDu, false};
    }
    if ((b0 == 0xE0u && bytes[1] < 0xA0u) ||
        (b0 == 0xEDu && bytes[1] >= 0xA0u)) {
      return {1, 0xFFFDu, false};
    }
    return {3,
            ((b0 & 0x0Fu) << 12) | ((bytes[1] & 0x3Fu) << 6) |
                (bytes[2] & 0x3Fu),
            true};
  }
  if (b0 < 0xF1u || b0 > 0xF4u) {
    return {1, 0xFFFDu, false};
  }
  if (pos + 3 >= input.size() || !continuation(bytes[1]) ||
      !continuation(bytes[2]) || !continuation(bytes[3])) {
    return {1, 0xFFFDu, false};
  }
  if ((b0 == 0xF0u && bytes[1] < 0x90u) ||
      (b0 == 0xF4u && bytes[1] >= 0x90u)) {
    return {1, 0xFFFDu, false};
  }
  return {4,
          ((b0 & 0x07u) << 18) | ((bytes[1] & 0x3Fu) << 12) |
              ((bytes[2] & 0x3Fu) << 6) | (bytes[3] & 0x3Fu),
          true};
}

void append_utf8(std::uint32_t cp, std::string &out) {
  if (cp <= 0x7Fu) {
    out.push_back(static_cast<char>(cp));
  } else if (cp <= 0x7FFu) {
    out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
    out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
  } else if (cp <= 0xFFFFu) {
    out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
    out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
    out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
  } else {
    out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
    out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
    out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
    out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
  }
}

} // namespace fastlex
