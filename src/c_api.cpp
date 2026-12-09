#include "fastlex/c_api.h"
#include "fastlex/fastlex.h"

#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <limits>
#include <new>
#include <string_view>
#include <vector>

namespace {

static_assert(sizeof(fastlex::Token) == sizeof(fastlex_token),
              "token ABI layout changed");
static_assert(offsetof(fastlex::Token, start) ==
                  offsetof(fastlex_token, start),
              "token offset ABI changed");
static_assert(sizeof(fastlex::Diagnostic) == sizeof(fastlex_diagnostic),
              "diagnostic ABI layout changed");

void write_error(char *error, std::uint32_t capacity, const char *message) {
  if (error == nullptr || capacity == 0) {
    return;
  }
  const std::size_t length =
      std::min<std::size_t>(capacity - 1, std::strlen(message));
  std::memcpy(error, message, length);
  error[length] = '\0';
}

bool empty_output(fastlex_batch_output *out) {
  return out->results == nullptr && out->tokens == nullptr &&
         out->diagnostics == nullptr;
}

} // namespace

extern "C" {

FASTLEX_API int fastlex_scan_batch(const fastlex_input *inputs,
                                   std::uint32_t count,
                                   const fastlex_scan_options *options,
                                   fastlex_batch_output *out, char *error,
                                   std::uint32_t error_capacity) {
  if (out == nullptr) {
    write_error(error, error_capacity, "output pointer must not be null");
    return -1;
  }
  std::memset(out, 0, sizeof(*out));
  if (count > 0 && inputs == nullptr) {
    write_error(error, error_capacity, "inputs pointer must not be null");
    return -2;
  }

  fastlex_scan_options default_options = {0, 0, 1, 1};
  const fastlex_scan_options *opts =
      options != nullptr ? options : &default_options;
  fastlex::Options cpp_options;
  cpp_options.include_whitespace = opts->include_whitespace != 0;
  cpp_options.include_eof = opts->include_eof != 0;
  cpp_options.collect_diagnostics = opts->collect_diagnostics != 0;
  cpp_options.validate_utf8 = opts->validate_utf8 != 0;

  for (std::uint32_t i = 0; i < count; ++i) {
    if (inputs[i].length > std::numeric_limits<std::uint32_t>::max()) {
      write_error(error, error_capacity,
                  "one input exceeds the 32-bit offset limit");
      return -3;
    }
    if (inputs[i].length > 0 && inputs[i].data == nullptr) {
      write_error(error, error_capacity, "input data must not be null");
      return -4;
    }
  }

  try {
    std::vector<std::string_view> views;
    views.reserve(count);
    for (std::uint32_t i = 0; i < count; ++i) {
      const char *data = inputs[i].data != nullptr
                             ? reinterpret_cast<const char *>(inputs[i].data)
                             : "";
      views.emplace_back(data, static_cast<std::size_t>(inputs[i].length));
    }

    std::vector<fastlex::ScanResult> scanned;
    fastlex::scan_batch(views.data(), views.size(), cpp_options, scanned);

    std::uint64_t total_tokens = 0;
    std::uint64_t total_diagnostics = 0;
    for (const auto &item : scanned) {
      total_tokens += item.tokens.size();
      total_diagnostics += item.diagnostics.size();
    }
    if (total_tokens > std::numeric_limits<std::uint32_t>::max() ||
        total_diagnostics > std::numeric_limits<std::uint32_t>::max()) {
      write_error(error, error_capacity,
                  "batch produced more than 2^32-offset records");
      return -5;
    }

    fastlex_result *results = nullptr;
    fastlex_token *tokens = nullptr;
    fastlex_diagnostic *diagnostics = nullptr;
    if (count > 0) {
      results = static_cast<fastlex_result *>(
          std::calloc(count, sizeof(fastlex_result)));
    }
    if (total_tokens > 0) {
      tokens = static_cast<fastlex_token *>(
          std::malloc(static_cast<std::size_t>(total_tokens) *
                      sizeof(fastlex_token)));
    }
    if (total_diagnostics > 0) {
      diagnostics = static_cast<fastlex_diagnostic *>(
          std::malloc(static_cast<std::size_t>(total_diagnostics) *
                      sizeof(fastlex_diagnostic)));
    }
    if ((count > 0 && results == nullptr) ||
        (total_tokens > 0 && tokens == nullptr) ||
        (total_diagnostics > 0 && diagnostics == nullptr)) {
      std::free(results);
      std::free(tokens);
      std::free(diagnostics);
      write_error(error, error_capacity, "allocation failed");
      return -6;
    }

    std::uint32_t token_offset = 0;
    std::uint32_t diagnostic_offset = 0;
    for (std::uint32_t i = 0; i < count; ++i) {
      const auto &item = scanned[i];
      fastlex_result &target = results[i];
      target.input_bytes = static_cast<std::uint32_t>(item.bytes_scanned);
      target.token_offset = token_offset;
      target.token_count = static_cast<std::uint32_t>(item.tokens.size());
      target.diagnostic_offset = diagnostic_offset;
      target.diagnostic_count =
          static_cast<std::uint32_t>(item.diagnostics.size());

      if (!item.tokens.empty()) {
        std::memcpy(tokens + token_offset, item.tokens.data(),
                    item.tokens.size() * sizeof(fastlex_token));
        token_offset += static_cast<std::uint32_t>(item.tokens.size());
      }
      for (const auto &source : item.diagnostics) {
        fastlex_diagnostic &diag = diagnostics[diagnostic_offset++];
        diag.code = static_cast<std::uint8_t>(source.code);
        diag.start = static_cast<std::uint32_t>(source.start);
        diag.end = static_cast<std::uint32_t>(source.end);
        diag.char_start = static_cast<std::uint32_t>(source.char_start);
        diag.char_end = static_cast<std::uint32_t>(source.char_end);
      }
    }

    out->result_count = count;
    out->results = results;
    out->tokens = tokens;
    out->diagnostics = diagnostics;
    out->token_count = total_tokens;
    out->diagnostic_count = total_diagnostics;
    return 0;
  } catch (const std::bad_alloc &) {
    write_error(error, error_capacity, "out of memory");
    return -7;
  } catch (const std::exception &exception) {
    write_error(error, error_capacity, exception.what());
    return -8;
  } catch (...) {
    write_error(error, error_capacity, "unknown failure");
    return -9;
  }
}

FASTLEX_API void fastlex_free_batch(fastlex_batch_output *out) {
  if (out == nullptr) {
    return;
  }
  if (empty_output(out)) {
    std::memset(out, 0, sizeof(*out));
    return;
  }
  std::free(out->results);
  std::free(out->tokens);
  std::free(out->diagnostics);
  std::memset(out, 0, sizeof(*out));
}

FASTLEX_API int fastlex_scan_batch_view(const fastlex_input *inputs,
                                        std::uint32_t count,
                                        const fastlex_scan_options *options,
                                        fastlex_view_output *out, char *error,
                                        std::uint32_t error_capacity) {
  if (out == nullptr) {
    write_error(error, error_capacity, "output pointer must not be null");
    return -1;
  }
  std::memset(out, 0, sizeof(*out));
  if (count > 0 && inputs == nullptr) {
    write_error(error, error_capacity, "inputs pointer must not be null");
    return -2;
  }

  fastlex_scan_options default_options = {0, 0, 1, 1};
  const fastlex_scan_options *opts =
      options != nullptr ? options : &default_options;
  fastlex::Options cpp_options;
  cpp_options.include_whitespace = opts->include_whitespace != 0;
  cpp_options.include_eof = opts->include_eof != 0;
  cpp_options.collect_diagnostics = opts->collect_diagnostics != 0;
  cpp_options.validate_utf8 = opts->validate_utf8 != 0;

  for (std::uint32_t i = 0; i < count; ++i) {
    if (inputs[i].length > std::numeric_limits<std::uint32_t>::max()) {
      write_error(error, error_capacity,
                  "one input exceeds the 32-bit offset limit");
      return -3;
    }
    if (inputs[i].length > 0 && inputs[i].data == nullptr) {
      write_error(error, error_capacity, "input data must not be null");
      return -4;
    }
  }

  std::vector<fastlex::ScanResult> *owner = nullptr;
  fastlex_result_view *results = nullptr;
  try {
    std::vector<std::string_view> views;
    views.reserve(count);
    for (std::uint32_t i = 0; i < count; ++i) {
      const char *data = inputs[i].data != nullptr
                             ? reinterpret_cast<const char *>(inputs[i].data)
                             : "";
      views.emplace_back(data, static_cast<std::size_t>(inputs[i].length));
    }

    owner = new std::vector<fastlex::ScanResult>();
    fastlex::scan_batch(views.data(), views.size(), cpp_options, *owner);
    if (count > 0) {
      results = static_cast<fastlex_result_view *>(
          std::calloc(count, sizeof(fastlex_result_view)));
      if (results == nullptr) {
        delete owner;
        owner = nullptr;
        write_error(error, error_capacity, "allocation failed");
        return -6;
      }
    }

    for (std::uint32_t i = 0; i < count; ++i) {
      const auto &item = (*owner)[i];
      results[i].tokens =
          reinterpret_cast<const fastlex_token *>(item.tokens.data());
      results[i].diagnostics = reinterpret_cast<const fastlex_diagnostic *>(
          item.diagnostics.data());
      results[i].input_bytes = static_cast<std::uint32_t>(item.bytes_scanned);
      results[i].token_count = static_cast<std::uint32_t>(item.tokens.size());
      results[i].diagnostic_count =
          static_cast<std::uint32_t>(item.diagnostics.size());
    }
    out->result_count = count;
    out->results = results;
    out->owner = owner;
    return 0;
  } catch (const std::bad_alloc &) {
    std::free(results);
    delete owner;
    write_error(error, error_capacity, "out of memory");
    return -7;
  } catch (const std::exception &exception) {
    std::free(results);
    delete owner;
    write_error(error, error_capacity, exception.what());
    return -8;
  } catch (...) {
    std::free(results);
    delete owner;
    write_error(error, error_capacity, "unknown failure");
    return -9;
  }
}

FASTLEX_API void fastlex_free_batch_view(fastlex_view_output *out) {
  if (out == nullptr) {
    return;
  }
  std::free(out->results);
  delete static_cast<std::vector<fastlex::ScanResult> *>(out->owner);
  std::memset(out, 0, sizeof(*out));
}

FASTLEX_API int fastlex_decode_string(const std::uint8_t *data,
                                      std::uint32_t length, std::uint8_t strict,
                                      std::uint8_t *output,
                                      std::uint32_t output_capacity,
                                      std::uint32_t *output_length,
                                      std::uint16_t *flags) {
  if (output_length == nullptr) {
    return -1;
  }
  if (length > 0 && data == nullptr) {
    return -2;
  }
  if (output_capacity > 0 && output == nullptr) {
    return -3;
  }
  try {
    std::string decoded;
    std::uint16_t detected = 0;
    const char *source =
        data != nullptr ? reinterpret_cast<const char *>(data) : "";
    const bool ok = fastlex::decode_string(std::string_view(source, length),
                                           strict != 0, decoded, &detected);
    if (decoded.size() > std::numeric_limits<std::uint32_t>::max()) {
      return -4;
    }
    *output_length = static_cast<std::uint32_t>(decoded.size());
    if (flags != nullptr) {
      *flags = detected;
    }
    if (decoded.size() > output_capacity) {
      return -5;
    }
    if (!decoded.empty()) {
      std::memcpy(output, decoded.data(), decoded.size());
    }
    return ok ? 0 : 1;
  } catch (const std::bad_alloc &) {
    return -6;
  } catch (...) {
    return -7;
  }
}

FASTLEX_API const char *fastlex_version(void) { return "0.1.0"; }

} // extern "C"
