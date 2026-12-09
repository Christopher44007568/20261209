#ifndef FASTLEX_C_API_H
#define FASTLEX_C_API_H

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32) && defined(FASTLEX_BUILD_DLL)
#define FASTLEX_API __declspec(dllexport)
#elif defined(_WIN32)
#define FASTLEX_API __declspec(dllimport)
#else
#define FASTLEX_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

enum fastlex_kind_c {
  FASTLEX_INVALID = 0,
  FASTLEX_WHITESPACE = 1,
  FASTLEX_STRING = 2,
  FASTLEX_NUMBER = 3,
  FASTLEX_TRUE = 4,
  FASTLEX_FALSE = 5,
  FASTLEX_NULL = 6,
  FASTLEX_OBJECT_START = 7,
  FASTLEX_OBJECT_END = 8,
  FASTLEX_ARRAY_START = 9,
  FASTLEX_ARRAY_END = 10,
  FASTLEX_COLON = 11,
  FASTLEX_COMMA = 12,
  FASTLEX_EOF = 13
};

typedef struct {
  const uint8_t *data;
  uint64_t length;
} fastlex_input;

typedef struct {
  uint8_t include_whitespace;
  uint8_t include_eof;
  uint8_t collect_diagnostics;
  uint8_t validate_utf8;
} fastlex_scan_options;

// All offsets are 32-bit. A single input may be at most UINT32_MAX bytes.
typedef struct {
  uint8_t kind;
  uint8_t reserved;
  uint16_t flags;
  uint32_t start;
  uint32_t end;
  uint32_t char_start;
  uint32_t char_end;
} fastlex_token;

typedef struct {
  uint8_t code;
  uint8_t reserved[3];
  uint32_t start;
  uint32_t end;
  uint32_t char_start;
  uint32_t char_end;
} fastlex_diagnostic;

typedef struct {
  uint32_t input_bytes;
  uint32_t token_offset;
  uint32_t token_count;
  uint32_t diagnostic_offset;
  uint32_t diagnostic_count;
} fastlex_result;

typedef struct {
  uint32_t result_count;
  uint32_t reserved;
  fastlex_result *results;
  fastlex_token *tokens;
  fastlex_diagnostic *diagnostics;
  uint64_t token_count;
  uint64_t diagnostic_count;
} fastlex_batch_output;

typedef struct {
  const fastlex_token *tokens;
  const fastlex_diagnostic *diagnostics;
  uint32_t input_bytes;
  uint32_t token_count;
  uint32_t diagnostic_count;
  uint32_t reserved;
} fastlex_result_view;

typedef struct {
  uint32_t result_count;
  uint32_t reserved;
  fastlex_result_view *results;
  void *owner;
} fastlex_view_output;

// Scans count inputs in one call. On success returns 0 and fills out; the
// caller must pass out to fastlex_free_batch exactly once. On failure out is
// left empty, a negative status is returned, and error receives a message.
FASTLEX_API int fastlex_scan_batch(const fastlex_input *inputs, uint32_t count,
                                   const fastlex_scan_options *options,
                                   fastlex_batch_output *out, char *error,
                                   uint32_t error_capacity);

FASTLEX_API void fastlex_free_batch(fastlex_batch_output *out);

// Zero-copy variant used by the Python frontend. The returned token and
// diagnostic pointers borrow storage owned by out->owner. Keep the
// fastlex_view_output alive and call fastlex_free_batch_view once when views
// are no longer needed.
FASTLEX_API int fastlex_scan_batch_view(const fastlex_input *inputs,
                                        uint32_t count,
                                        const fastlex_scan_options *options,
                                        fastlex_view_output *out, char *error,
                                        uint32_t error_capacity);

FASTLEX_API void fastlex_free_batch_view(fastlex_view_output *out);

// Decodes one raw JSON string literal. Returns 0 when decoding succeeded, 1
// when strict mode rejected malformed input, and a negative value on argument
// or capacity errors. When output is too small, output_length receives the
// required size.
FASTLEX_API int fastlex_decode_string(const uint8_t *data, uint32_t length,
                                      uint8_t strict, uint8_t *output,
                                      uint32_t output_capacity,
                                      uint32_t *output_length,
                                      uint16_t *flags);

FASTLEX_API const char *fastlex_version(void);

#ifdef __cplusplus
}
#endif

#endif
