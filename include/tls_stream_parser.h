#ifndef TLS_STREAM_PARSER_H
#define TLS_STREAM_PARSER_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define TLS_RECORD_HEADER_LEN 5u
#define TLS_RECORD_MAX_PAYLOAD 16384u
#define TLS_HANDSHAKE_HEADER_LEN 4u
#define TLS_HANDSHAKE_MAX_MSG 16384u
#define TLS_PARSER_STATE_BUDGET 65536u

typedef enum tls_content_type {
    TLS_CT_CHANGE_CIPHER_SPEC = 20,
    TLS_CT_ALERT = 21,
    TLS_CT_HANDSHAKE = 22,
    TLS_CT_APPLICATION_DATA = 23,
    TLS_CT_HEARTBEAT = 24
} tls_content_type;

typedef enum tls_event_type {
    TLS_EV_HANDSHAKE = 1,
    TLS_EV_ALERT,
    TLS_EV_RECORD,
    TLS_EV_ERROR
} tls_event_type;

typedef enum tls_error_code {
    TLS_ERR_NONE = 0,
    TLS_ERR_BAD_VERSION,
    TLS_ERR_OVERSIZED_RECORD,
    TLS_ERR_OVERSIZED_HANDSHAKE,
    TLS_ERR_MALFORMED_ALERT,
    TLS_ERR_TRUNCATED,
    TLS_ERR_ABRUPT_CLOSE,
    TLS_ERR_CALLBACK_ABORTED
} tls_error_code;

typedef struct tls_event {
    tls_event_type type;
    uint64_t offset;
    uint8_t content_type;
    uint16_t version;
    union {
        struct {
            uint8_t msg_type;
            uint64_t msg_offset;
            const uint8_t *data;
            size_t len;
        } handshake;
        struct {
            uint8_t level;
            uint8_t description;
        } alert;
        struct {
            size_t payload_len;
        } record;
        struct {
            tls_error_code code;
            const char *message;
        } error;
    } u;
} tls_event;

/* Returning non-zero stops the parser; the error is reported as
 * TLS_ERR_CALLBACK_ABORTED. Event pointers and their backing memory are only
 * valid for the duration of the callback. */
typedef int (*tls_event_cb)(const tls_event *event, void *user_data);

typedef struct tls_parser tls_parser;

size_t tls_parser_size(void);
void tls_parser_init(tls_parser *storage, tls_event_cb cb, void *user_data);
void tls_parser_reset(tls_parser *p);

/* Feeds any number of bytes; safe to call repeatedly with arbitrary chunk
 * boundaries. Returns 0 while the stream is parseable, non-zero once a fatal
 * condition (truncation / abrupt finish / callback abort) has been reached. */
int tls_parser_feed(tls_parser *p, const uint8_t *data, size_t len);
int tls_parser_finish(tls_parser *p);

int tls_parser_fatal(const tls_parser *p);
int tls_parser_closed(const tls_parser *p);
tls_error_code tls_parser_error(const tls_parser *p);
uint64_t tls_parser_bytes_consumed(const tls_parser *p);

typedef struct tls_extension {
    uint16_t type;
    const uint8_t *data;
    uint16_t len;
} tls_extension;

typedef struct tls_ext_iter {
    const uint8_t *base;
    const uint8_t *cursor;
    const uint8_t *end;
} tls_ext_iter;

/* Bounded walker over a TLS "extensions" region (sequence of u16 type,
 * u16 length, opaque data). Never reads outside [base, base+region_len). */
void tls_ext_iter_init(tls_ext_iter *it, const uint8_t *base, size_t region_len);
int tls_ext_iter_next(tls_ext_iter *it, tls_extension *out);

const char *tls_error_str(tls_error_code code);

#ifdef __cplusplus
}
#endif

#endif
