#include "tls_stream_parser.h"

#include <string.h>

#define TLS_MIN_RECORD_VERSION 0x0300u
#define TLS_MAX_RECORD_VERSION 0x0304u

#define ALERT_TABLE_CAP 256u
#define ALERT_EMPTY 0xFFFFFFFFu

enum parser_phase {
    PHASE_HEADER = 0,
    PHASE_PAYLOAD,
    PHASE_SKIP_RECORD
};

enum hs_phase {
    HS_HEADER = 0,
    HS_BODY,
    HS_SKIP
};

struct tls_parser {
    tls_event_cb cb;
    void *user_data;

    uint64_t consumed;
    int fatal;
    int closed;
    tls_error_code error;

    enum parser_phase phase;
    uint8_t hdr[TLS_RECORD_HEADER_LEN];
    size_t hdr_used;

    uint64_t rec_offset;
    uint8_t rec_type;
    uint16_t rec_version;
    int rec_version_bad;
    uint32_t rec_len;
    uint32_t rec_got;
    uint32_t skip_remaining;
    uint8_t rec_buf[TLS_RECORD_MAX_PAYLOAD];

    enum hs_phase hs_phase;
    uint8_t hs_hdr[TLS_HANDSHAKE_HEADER_LEN];
    size_t hs_hdr_used;
    uint64_t hs_offset;
    uint64_t hs_start_offset;
    uint8_t hs_type;
    uint32_t hs_len;
    uint32_t hs_got;
    uint32_t hs_skip_remaining;
    uint8_t hs_buf[TLS_HANDSHAKE_MAX_MSG];

    uint32_t alert_seen[ALERT_TABLE_CAP];
};

const char *tls_error_str(tls_error_code code)
{
    switch (code) {
    case TLS_ERR_NONE:
        return "no error";
    case TLS_ERR_BAD_VERSION:
        return "invalid record layer version";
    case TLS_ERR_OVERSIZED_RECORD:
        return "record declares a payload larger than 16384 bytes";
    case TLS_ERR_OVERSIZED_HANDSHAKE:
        return "handshake message declares a body larger than 16384 bytes";
    case TLS_ERR_MALFORMED_ALERT:
        return "alert record payload is not a sequence of two-byte alerts";
    case TLS_ERR_TRUNCATED:
        return "stream ended in the middle of a record or handshake message";
    case TLS_ERR_ABRUPT_CLOSE:
        return "stream ended without a close_notify alert";
    case TLS_ERR_CALLBACK_ABORTED:
        return "event callback requested termination";
    }
    return "unknown error";
}

size_t tls_parser_size(void)
{
    return sizeof(struct tls_parser);
}

void tls_parser_reset(tls_parser *p)
{
    tls_event_cb cb = p->cb;
    void *user_data = p->user_data;
    memset(p, 0, sizeof(*p));
    p->cb = cb;
    p->user_data = user_data;
    for (size_t i = 0; i < ALERT_TABLE_CAP; ++i) {
        p->alert_seen[i] = ALERT_EMPTY;
    }
}

void tls_parser_init(tls_parser *storage, tls_event_cb cb, void *user_data)
{
    memset(storage, 0, sizeof(*storage));
    storage->cb = cb;
    storage->user_data = user_data;
    for (size_t i = 0; i < ALERT_TABLE_CAP; ++i) {
        storage->alert_seen[i] = ALERT_EMPTY;
    }
}

int tls_parser_fatal(const tls_parser *p)
{
    return p->fatal;
}

int tls_parser_closed(const tls_parser *p)
{
    return p->closed;
}

tls_error_code tls_parser_error(const tls_parser *p)
{
    return p->error;
}

uint64_t tls_parser_bytes_consumed(const tls_parser *p)
{
    return p->consumed;
}

static int emit_event(tls_parser *p, const tls_event *ev)
{
    if (p->cb == NULL) {
        return 0;
    }
    if (p->cb(ev, p->user_data) != 0) {
        p->fatal = 1;
        p->error = TLS_ERR_CALLBACK_ABORTED;
        return -1;
    }
    return 0;
}

static int emit_error(tls_parser *p, tls_error_code code, uint64_t offset)
{
    tls_event ev;
    memset(&ev, 0, sizeof(ev));
    ev.type = TLS_EV_ERROR;
    ev.offset = offset;
    ev.u.error.code = code;
    ev.u.error.message = tls_error_str(code);
    return emit_event(p, &ev);
}

static void set_fatal(tls_parser *p, tls_error_code code)
{
    p->fatal = 1;
    p->error = code;
}

void tls_ext_iter_init(tls_ext_iter *it, const uint8_t *base, size_t region_len)
{
    it->base = base;
    it->cursor = base;
    it->end = base + region_len;
}

int tls_ext_iter_next(tls_ext_iter *it, tls_extension *out)
{
    const uint8_t *cur = it->cursor;
    if (cur >= it->end) {
        return 0;
    }
    if ((size_t)(it->end - cur) < 4u) {
        return -1;
    }
    uint16_t type = (uint16_t)(((uint16_t)cur[0] << 8) | cur[1]);
    uint16_t len = (uint16_t)(((uint16_t)cur[2] << 8) | cur[3]);
    const uint8_t *data = cur + 4;
    if ((size_t)(it->end - data) < (size_t)len) {
        return -1;
    }
    out->type = type;
    out->len = len;
    out->data = data;
    it->cursor = data + len;
    return 1;
}

static int emit_alert(tls_parser *p, uint8_t level, uint8_t desc, uint64_t offset)
{
    uint32_t key = ((uint32_t)level << 8) | desc;
    uint32_t slot = key & (ALERT_TABLE_CAP - 1u);
    for (size_t probe = 0; probe < ALERT_TABLE_CAP; ++probe) {
        uint32_t idx = (slot + probe) & (ALERT_TABLE_CAP - 1u);
        uint32_t seen = p->alert_seen[idx];
        if (seen == ALERT_EMPTY) {
            p->alert_seen[idx] = key;
            tls_event ev;
            memset(&ev, 0, sizeof(ev));
            ev.type = TLS_EV_ALERT;
            ev.offset = offset;
            ev.content_type = TLS_CT_ALERT;
            ev.u.alert.level = level;
            ev.u.alert.description = desc;
            if (emit_event(p, &ev) != 0) {
                return -1;
            }
            if (desc == 0u) {
                p->closed = 1;
            }
            return 0;
        }
        if (seen == key) {
            return 0;
        }
    }
    return 0;
}

static int process_alert_record(tls_parser *p, uint64_t rec_offset)
{
    if ((p->rec_len & 1u) != 0u) {
        if (emit_error(p, TLS_ERR_MALFORMED_ALERT, rec_offset + TLS_RECORD_HEADER_LEN) != 0) {
            return -1;
        }
        return 0;
    }
    for (uint32_t i = 0; i + 1u < p->rec_len; i += 2u) {
        uint64_t offset = rec_offset + TLS_RECORD_HEADER_LEN + i;
        if (emit_alert(p, p->rec_buf[i], p->rec_buf[i + 1u], offset) != 0) {
            return -1;
        }
        if (p->closed) {
            break;
        }
    }
    return 0;
}

static int emit_handshake(tls_parser *p)
{
    tls_event ev;
    memset(&ev, 0, sizeof(ev));
    ev.type = TLS_EV_HANDSHAKE;
    ev.offset = p->hs_offset;
    ev.content_type = TLS_CT_HANDSHAKE;
    ev.u.handshake.msg_type = p->hs_type;
    ev.u.handshake.msg_offset = p->hs_offset;
    ev.u.handshake.data = p->hs_buf;
    ev.u.handshake.len = p->hs_got;
    return emit_event(p, &ev);
}

static int hs_feed(tls_parser *p, const uint8_t *data, size_t len, uint64_t payload_offset)
{
    size_t pos = 0;
    while (pos < len) {
        if (p->hs_phase == HS_HEADER) {
            size_t need = TLS_HANDSHAKE_HEADER_LEN - p->hs_hdr_used;
            size_t take = len - pos < need ? len - pos : need;
            if (p->hs_hdr_used == 0u) {
                p->hs_start_offset = payload_offset + pos;
            }
            memcpy(p->hs_hdr + p->hs_hdr_used, data + pos, take);
            p->hs_hdr_used += take;
            pos += take;
            if (p->hs_hdr_used < TLS_HANDSHAKE_HEADER_LEN) {
                break;
            }
            p->hs_type = p->hs_hdr[0];
            p->hs_len = (uint32_t)(((uint32_t)p->hs_hdr[1] << 16) |
                                   ((uint32_t)p->hs_hdr[2] << 8) |
                                   (uint32_t)p->hs_hdr[3]);
            p->hs_offset = p->hs_start_offset;
            p->hs_got = 0;
            if (p->hs_len > TLS_HANDSHAKE_MAX_MSG) {
                if (emit_error(p, TLS_ERR_OVERSIZED_HANDSHAKE,
                               p->hs_offset + 1u) != 0) {
                    return -1;
                }
                p->hs_skip_remaining = p->hs_len;
                p->hs_phase = HS_SKIP;
            } else {
                p->hs_phase = HS_BODY;
            }
        } else if (p->hs_phase == HS_BODY) {
            uint32_t need = p->hs_len - p->hs_got;
            size_t take = (size_t)need < len - pos ? (size_t)need : len - pos;
            memcpy(p->hs_buf + p->hs_got, data + pos, take);
            p->hs_got += (uint32_t)take;
            pos += take;
            if (p->hs_got == p->hs_len) {
                if (emit_handshake(p) != 0) {
                    return -1;
                }
                p->hs_phase = HS_HEADER;
                p->hs_hdr_used = 0;
            }
        } else {
            uint32_t need = p->hs_skip_remaining;
            size_t take = (size_t)need < len - pos ? (size_t)need : len - pos;
            p->hs_skip_remaining -= (uint32_t)take;
            pos += take;
            if (p->hs_skip_remaining == 0u) {
                p->hs_phase = HS_HEADER;
                p->hs_hdr_used = 0;
            }
        }
    }
    return 0;
}

static int emit_generic_record(tls_parser *p)
{
    tls_event ev;
    memset(&ev, 0, sizeof(ev));
    ev.type = TLS_EV_RECORD;
    ev.offset = p->rec_offset;
    ev.content_type = p->rec_type;
    ev.version = p->rec_version;
    ev.u.record.payload_len = p->rec_len;
    return emit_event(p, &ev);
}

static int process_record(tls_parser *p)
{
    if (p->rec_version_bad) {
        return 0;
    }
    switch (p->rec_type) {
    case TLS_CT_ALERT:
        return process_alert_record(p, p->rec_offset);
    case TLS_CT_HANDSHAKE:
        return hs_feed(p, p->rec_buf, p->rec_len,
                       p->rec_offset + TLS_RECORD_HEADER_LEN);
    default:
        return emit_generic_record(p);
    }
}

static int begin_record(tls_parser *p)
{
    p->rec_type = p->hdr[0];
    p->rec_version = (uint16_t)(((uint16_t)p->hdr[1] << 8) | p->hdr[2]);
    p->rec_len = (uint32_t)(((uint32_t)p->hdr[3] << 8) | p->hdr[4]);
    p->rec_got = 0;
    p->rec_version_bad = 0;

    if (p->rec_version < TLS_MIN_RECORD_VERSION ||
        p->rec_version > TLS_MAX_RECORD_VERSION) {
        p->rec_version_bad = 1;
        if (emit_error(p, TLS_ERR_BAD_VERSION, p->rec_offset + 1u) != 0) {
            return -1;
        }
    }
    if (p->rec_len > TLS_RECORD_MAX_PAYLOAD) {
        if (emit_error(p, TLS_ERR_OVERSIZED_RECORD, p->rec_offset + 3u) != 0) {
            return -1;
        }
        p->skip_remaining = p->rec_len;
        p->phase = PHASE_SKIP_RECORD;
    } else {
        p->phase = PHASE_PAYLOAD;
    }
    return 0;
}

int tls_parser_feed(tls_parser *p, const uint8_t *data, size_t len)
{
    size_t pos = 0;
    while (pos < len && !p->fatal && !p->closed) {
        if (p->phase == PHASE_HEADER) {
            size_t need = TLS_RECORD_HEADER_LEN - p->hdr_used;
            size_t take = len - pos < need ? len - pos : need;
            if (p->hdr_used == 0u) {
                p->rec_offset = p->consumed;
            }
            memcpy(p->hdr + p->hdr_used, data + pos, take);
            p->hdr_used += take;
            p->consumed += take;
            pos += take;
            if (p->hdr_used == TLS_RECORD_HEADER_LEN) {
                if (begin_record(p) != 0) {
                    return -1;
                }
            }
        } else if (p->phase == PHASE_PAYLOAD) {
            uint32_t need = p->rec_len - p->rec_got;
            size_t take = (size_t)need < len - pos ? (size_t)need : len - pos;
            memcpy(p->rec_buf + p->rec_got, data + pos, take);
            p->rec_got += (uint32_t)take;
            p->consumed += take;
            pos += take;
            if (p->rec_got == p->rec_len) {
                if (process_record(p) != 0) {
                    return -1;
                }
                p->phase = PHASE_HEADER;
                p->hdr_used = 0;
            }
        } else {
            uint32_t need = p->skip_remaining;
            size_t take = (size_t)need < len - pos ? (size_t)need : len - pos;
            p->skip_remaining -= (uint32_t)take;
            p->consumed += take;
            pos += take;
            if (p->skip_remaining == 0u) {
                p->phase = PHASE_HEADER;
                p->hdr_used = 0;
            }
        }
    }
    return p->fatal ? -1 : 0;
}

int tls_parser_finish(tls_parser *p)
{
    if (p->fatal) {
        return -1;
    }
    if (p->closed) {
        return 0;
    }
    int incomplete_record = p->phase != PHASE_HEADER || p->hdr_used != 0u;
    int incomplete_handshake = p->hs_phase != HS_HEADER || p->hs_hdr_used != 0u;
    if (incomplete_record || incomplete_handshake) {
        set_fatal(p, TLS_ERR_TRUNCATED);
        if (emit_error(p, TLS_ERR_TRUNCATED, p->consumed) != 0) {
            return -1;
        }
        return -1;
    }
    set_fatal(p, TLS_ERR_ABRUPT_CLOSE);
    if (emit_error(p, TLS_ERR_ABRUPT_CLOSE, p->consumed) != 0) {
        return -1;
    }
    return -1;
}

#if defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(sizeof(struct tls_parser) <= TLS_PARSER_STATE_BUDGET,
               "per-connection parser state must stay within 64 KiB");
#endif
