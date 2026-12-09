#define _POSIX_C_SOURCE 200809L

#include "tls_stream_parser.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct seq_event {
    tls_event_type type;
    uint64_t offset;
    uint8_t content_type;
    uint16_t version;
    uint8_t a;
    uint8_t b;
    uint8_t hs_type;
    uint64_t hs_offset;
    size_t data_len;
    uint8_t *data;
    tls_error_code err;
} seq_event;

typedef struct sequence {
    seq_event *items;
    size_t count;
    size_t cap;
} sequence;

static int seq_cb(const tls_event *ev, void *user_data)
{
    sequence *sq = (sequence *)user_data;
    if (sq->count == sq->cap) {
        sq->cap = sq->cap ? sq->cap * 2u : 32u;
        sq->items = (seq_event *)realloc(sq->items, sq->cap * sizeof(*sq->items));
    }
    seq_event *dst = &sq->items[sq->count++];
    memset(dst, 0, sizeof(*dst));
    dst->type = ev->type;
    dst->offset = ev->offset;
    dst->content_type = ev->content_type;
    dst->version = ev->version;
    dst->err = ev->type == TLS_EV_ERROR ? ev->u.error.code : TLS_ERR_NONE;
    if (ev->type == TLS_EV_ALERT) {
        dst->a = ev->u.alert.level;
        dst->b = ev->u.alert.description;
    } else if (ev->type == TLS_EV_HANDSHAKE) {
        dst->hs_type = ev->u.handshake.msg_type;
        dst->hs_offset = ev->u.handshake.msg_offset;
        dst->data_len = ev->u.handshake.len;
        dst->data = (uint8_t *)malloc(dst->data_len ? dst->data_len : 1u);
        memcpy(dst->data, ev->u.handshake.data, dst->data_len);
    }
    return 0;
}

static void seq_free(sequence *sq)
{
    for (size_t i = 0; i < sq->count; ++i) {
        free(sq->items[i].data);
    }
    free(sq->items);
    memset(sq, 0, sizeof(*sq));
}

static int seq_equal(const sequence *x, const sequence *y)
{
    if (x->count != y->count) {
        return 0;
    }
    for (size_t i = 0; i < x->count; ++i) {
        const seq_event *a = &x->items[i];
        const seq_event *b = &y->items[i];
        if (a->type != b->type || a->offset != b->offset ||
            a->content_type != b->content_type || a->version != b->version ||
            a->a != b->a || a->b != b->b || a->hs_type != b->hs_type ||
            a->hs_offset != b->hs_offset || a->data_len != b->data_len ||
            a->err != b->err) {
            return 0;
        }
        if (a->type == TLS_EV_HANDSHAKE && a->data_len &&
            memcmp(a->data, b->data, a->data_len) != 0) {
            return 0;
        }
    }
    return 1;
}

static uint32_t rng_state;

static uint32_t rng_next(void)
{
    rng_state ^= rng_state << 13;
    rng_state ^= rng_state >> 17;
    rng_state ^= rng_state << 5;
    return rng_state;
}

static void emit_bytes(uint8_t **out, size_t *len, size_t *cap,
                       const uint8_t *src, size_t n)
{
    while (*len + n > *cap) {
        *cap *= 2u;
        *out = (uint8_t *)realloc(*out, *cap);
    }
    memcpy(*out + *len, src, n);
    *len += n;
}

static uint8_t *generate_stream(size_t *out_len)
{
    size_t cap = 4096u;
    size_t len = 0;
    uint8_t *buf = (uint8_t *)malloc(cap);
    int records = 1 + (int)(rng_next() % 12u);
    for (int r = 0; r < records; ++r) {
        uint8_t type = (uint8_t)(20u + (rng_next() % 5u));
        uint16_t version = (rng_next() % 6u == 0u)
                               ? (uint16_t)(0x0200u + (rng_next() % 0x200u))
                               : (uint16_t)(0x0300u + (rng_next() % 5u));
        size_t payload_len = (size_t)(rng_next() % 400u);
        if (rng_next() % 20u == 0u) {
            payload_len = 17000u + (rng_next() % 1000u);
        }
        uint8_t *payload = (uint8_t *)malloc(payload_len ? payload_len : 1u);
        for (size_t i = 0; i < payload_len; ++i) {
            payload[i] = (uint8_t)rng_next();
        }
        if (type == TLS_CT_ALERT && payload_len) {
            for (size_t i = 0; i + 1u < payload_len; i += 2u) {
                payload[i] = (uint8_t)(1u + (rng_next() % 3u));
                payload[i + 1u] = (uint8_t)(rng_next() % 80u);
            }
        }
        if (rng_next() % 8u == 0u && payload_len <= 512u) {
            size_t hdr_off = 0;
            while (hdr_off + 4u <= payload_len) {
                uint32_t hs_len = (uint32_t)rng_next() %
                                  (uint32_t)(payload_len - hdr_off - 3u);
                payload[hdr_off] = (uint8_t)(rng_next() % 16u);
                payload[hdr_off + 1u] = (uint8_t)(hs_len >> 16);
                payload[hdr_off + 2u] = (uint8_t)(hs_len >> 8);
                payload[hdr_off + 3u] = (uint8_t)hs_len;
                hdr_off += 4u + (size_t)hs_len;
            }
        }
        uint8_t hdr[5];
        hdr[0] = type;
        hdr[1] = (uint8_t)(version >> 8);
        hdr[2] = (uint8_t)version;
        hdr[3] = (uint8_t)(payload_len >> 8);
        hdr[4] = (uint8_t)payload_len;
        emit_bytes(&buf, &len, &cap, hdr, sizeof(hdr));
        emit_bytes(&buf, &len, &cap, payload, payload_len);
        free(payload);
    }
    if (rng_next() % 2u) {
        size_t cut = (size_t)(rng_next() % (uint32_t)(len + 1u));
        len = cut;
    }
    *out_len = len;
    return buf;
}

static void run(const uint8_t *data, size_t len, int mode, sequence *out, int *rc)
{
    tls_parser *p = (tls_parser *)malloc(tls_parser_size());
    tls_parser_init(p, seq_cb, out);
    size_t pos = 0;
    int feed_rc = 0;
    while (pos < len) {
        size_t take;
        if (mode == 0) {
            take = len - pos;
        } else if (mode > 0) {
            take = (size_t)mode;
        } else {
            take = 1u + (size_t)(rng_next() % 9u);
        }
        if (take > len - pos) {
            take = len - pos;
        }
        if (tls_parser_feed(p, data + pos, take) != 0) {
            feed_rc = -1;
            break;
        }
        pos += take;
    }
    *rc = feed_rc != 0 ? feed_rc : tls_parser_finish(p);
    free(p);
}

int main(int argc, char **argv)
{
    unsigned iterations = argc > 1 ? (unsigned)strtoul(argv[1], NULL, 10) : 2000u;
    rng_state = 0xC0FFEEu;
    for (unsigned it = 0; it < iterations; ++it) {
        size_t len = 0;
        uint8_t *data = generate_stream(&len);
        static const int modes[] = {0, 1, 2, 3, 7, -1};
        sequence reference;
        int rc_ref;
        memset(&reference, 0, sizeof(reference));
        run(data, len, 0, &reference, &rc_ref);
        for (size_t m = 0; m < sizeof(modes) / sizeof(modes[0]); ++m) {
            sequence probe;
            int rc;
            memset(&probe, 0, sizeof(probe));
            run(data, len, modes[m], &probe, &rc);
            if (rc != rc_ref || !seq_equal(&reference, &probe)) {
                fprintf(stderr, "mismatch at iteration %u mode %d len %zu\n",
                        it, modes[m], len);
                seq_free(&probe);
                seq_free(&reference);
                free(data);
                return 1;
            }
            seq_free(&probe);
        }
        seq_free(&reference);
        free(data);
    }
    printf("fuzz differential: %u streams, all chunking modes identical\n",
           iterations);
    return 0;
}
