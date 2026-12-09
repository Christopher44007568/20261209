#include "fastlex/fastlex.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <string_view>
#include <vector>

namespace {

std::string make_long_string(std::size_t bytes) {
  std::string input(bytes, 'a');
  if (input.size() < 2) {
    return input;
  }
  input.front() = '"';
  input.back() = '"';
  return input;
}

std::string make_objects(std::size_t target_bytes) {
  std::string input;
  input.reserve(target_bytes + 1024);
  input.push_back('[');
  bool first = true;
  while (input.size() < target_bytes) {
    if (!first) {
      input.push_back(',');
    }
    first = false;
    input.append(
        R"({"id":12345,"name":"alpha beta","active":true,"score":-12.5})");
  }
  input.push_back(']');
  return input;
}

std::string make_unicode(std::size_t target_bytes) {
  std::string input;
  input.reserve(target_bytes + 1024);
  input.push_back('[');
  bool first = true;
  while (input.size() < target_bytes) {
    if (!first) {
      input.push_back(',');
    }
    first = false;
    input.append(R"("你好，世界\ud83d\ude00\u4f60\u597d")");
  }
  input.push_back(']');
  return input;
}

double run_case(const char *name, std::string input) {
  fastlex::Options options;
  fastlex::ScanResult result;
  const std::size_t minimum_bytes = 64u << 20;
  std::size_t total_bytes = 0;
  std::size_t iterations = 0;
  const auto start = std::chrono::steady_clock::now();
  do {
    fastlex::scan(input, options, result);
    total_bytes += input.size();
    ++iterations;
  } while (total_bytes < minimum_bytes ||
           std::chrono::steady_clock::now() - start <
               std::chrono::milliseconds(350));
  const auto elapsed = std::chrono::steady_clock::now() - start;
  const double seconds =
      std::chrono::duration<double>(elapsed).count();
  const double mbps =
      static_cast<double>(total_bytes) / (1024.0 * 1024.0) / seconds;
  std::printf("%-18s %8.1f MB/s  %8zu tokens  %8zu diagnostics\n", name,
              mbps, result.tokens.size(), result.diagnostics.size());
  return mbps;
}

} // namespace

int main(int argc, char **argv) {
  const std::size_t size =
      argc > 1 ? static_cast<std::size_t>(std::strtoull(argv[1], nullptr, 10))
               : (32u << 20);
  std::printf("input size: %.1f MiB per document\n",
              static_cast<double>(size) / (1024.0 * 1024.0));
  double best = 0;
  best = std::max(best, run_case("long-string", make_long_string(size)));
  best = std::max(best, run_case("token-heavy", make_objects(size)));
  best = std::max(best, run_case("unicode+escapes", make_unicode(size)));
  std::printf("best: %.1f MB/s\n", best);
  if (best < 250.0) {
    std::fprintf(stderr, "performance target not met: %.1f < 250 MB/s\n", best);
    return 1;
  }
  return 0;
}
