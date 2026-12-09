#ifndef FASTLEX_UTF8_H
#define FASTLEX_UTF8_H

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

namespace fastlex {

struct Utf8Step {
  std::size_t length;
  std::uint32_t codepoint;
  bool valid;
};

Utf8Step utf8_step(std::string_view input, std::size_t pos) noexcept;
void append_utf8(std::uint32_t codepoint, std::string &out);

} // namespace fastlex

#endif
