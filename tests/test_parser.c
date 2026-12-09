#include "tls_stream_parser.h"

#include <assert.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct collected_event {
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
} collected_event;

typedef struct collector {
    collected_event *events;
    size_t count;
    size_t cap;
} collector;

static int collect_cb(const tls_event *ev, void *user_data)
{
    collector *c = (collector *)user_data;
    if (c->count == c->cap) {
        c->cap = c->cap ? c->cap * 2u : 16u;
        c->events = (collected_event *)realloc(c->events, c->cap * sizeof(*c->events));
        assert(c->events != NULL);
    }
    collected_event *dst = &c->events[c->count++];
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
        assert(dst->data != NULL);
        memcpy(dst->data, ev->u.handshake.data, dst->data_len);
    } else if (ev->type == TLS_EV_RECORD) {
        dst->data_len = ev->u.record.payload_len;
    }
    return 0;
}

static void collector_free(collector *c)
{
    for (size_t i = 0; i < c->count; ++i) {
        free(c->events[i].data);
    }
    free(c->events);
    memset(c, 0, sizeof(*c));
}

typedef struct stream {
    uint8_t *buf;
    size_t len;
    size_t cap;
} stream;

static void stream_init(stream *s)
{
    s->cap = 256;
    s->len = 0;
    s->buf = (uint8_t *)malloc(s->cap);
    assert(s->buf != NULL);
}

static void stream_put(stream *s, const uint8_t *data, size_t len)
{
    if (s->len + len > s->cap) {
        while (s->len + len > s->cap) {
            s->cap *= 2u;
        }
        s->buf = (uint8_t *)realloc(s->buf, s->cap);
        assert(s->buf != NULL);
    }
    memcpy(s->buf + s->len, data, len);
    s->len += len;
}

static void put_record(stream *s, uint8_t type, uint16_t version,
                       const uint8_t *payload, size_t len)
{
    uint8_t hdr[5];
    assert(len <= 0xFFFFu);
    hdr[0] = type;
    hdr[1] = (uint8_t)(version >> 8);
    hdr[2] = (uint8_t)version;
    hdr[3] = (uint8_t)(len >> 8);
    hdr[4] = (uint8_t)len;
    stream_put(s, hdr, sizeof(hdr));
    if (len) {
        stream_put(s, payload, len);
    }
}

static void run_once(const uint8_t *data, size_t len, int chunk,
                     collector *out, int *finish_rc)
{
    tls_parser *p = (tls_parser *)malloc(tls_parser_size());
    assert(p != NULL);
    memset(out, 0, sizeof(*out));
    tls_parser_init(p, collect_cb, out);
    int rc = 0;
    size_t pos = 0;
    while (pos < len) {
        size_t take = chunk > 0 ? (size_t)chunk : (1u + (size_t)rand() % 7u);
        if (take > len - pos) {
            take = len - pos;
        }
        if (tls_parser_feed(p, data + pos, take) != 0) {
            rc = -1;
            break;
        }
        pos += take;
    }
    *finish_rc = rc != 0 ? rc : tls_parser_finish(p);
    free(p);
}

static void expect_equal_events(const collector *a, const collector *b,
                                int rc_a, int rc_b)
{
    assert(rc_a == rc_b);
    assert(a->count == b->count);
    for (size_t i = 0; i < a->count; ++i) {
        const collected_event *x = &a->events[i];
        const collected_event *y = &b->events[i];
        assert(x->type == y->type);
        assert(x->offset == y->offset);
        assert(x->content_type == y->content_type);
        assert(x->version == y->version);
        assert(x->a == y->a && x->b == y->b);
        assert(x->hs_type == y->hs_type);
        assert(x->hs_offset == y->hs_offset);
        assert(x->data_len == y->data_len);
        assert(x->err == y->err);
        if (x->type == TLS_EV_HANDSHAKE && x->data_len) {
            assert(memcmp(x->data, y->data, x->data_len) == 0);
        }
    }
}

static void assert_chunk_invariant(const uint8_t *data, size_t len)
{
    static const int chunks[] = {1, 2, 3, 5, 7, 13, -1, 0};
    collector reference;
    int rc_ref;
    run_once(data, len, 4096, &reference, &rc_ref);
    for (size_t i = 0; i < sizeof(chunks) / sizeof(chunks[0]); ++i) {
        collector probe;
        int rc;
        run_once(data, len, chunks[i], &probe, &rc);
        expect_equal_events(&reference, &probe, rc_ref, rc);
        collector_free(&probe);
    }
    collector_free(&reference);
}

static int test_basic_records_and_offsets(void)
{
    stream s;
    stream_init(&s);
    uint8_t hs_body[32];
    for (size_t i = 0; i < sizeof(hs_body); ++i) {
        hs_body[i] = (uint8_t)(0x40u + i);
    }
    uint8_t hs_msg[36];
    hs_msg[0] = 1u;
    hs_msg[1] = 0u;
    hs_msg[2] = 0u;
    hs_msg[3] = 32u;
    memcpy(hs_msg + 4, hs_body, sizeof(hs_body));
    put_record(&s, TLS_CT_HANDSHAKE, 0x0303, hs_msg, sizeof(hs_msg));

    uint8_t ccs[1] = {1u};
    put_record(&s, TLS_CT_CHANGE_CIPHER_SPEC, 0x0303, ccs, 1);

    uint8_t alerts[4] = {2u, 40u, 2u, 0u};
    put_record(&s, TLS_CT_ALERT, 0x0303, alerts, sizeof(alerts));

    collector c;
    int rc;
    run_once(s.buf, s.len, 1, &c, &rc);
    assert(rc == 0);
    assert(c.count == 4);
    assert(c.events[0].type == TLS_EV_HANDSHAKE);
    assert(c.events[0].hs_type == 1u);
    assert(c.events[0].hs_offset == 5u);
    assert(c.events[0].data_len == 32u);
    assert(c.events[0].data[31] == 0x5fu);
    assert(c.events[1].type == TLS_EV_RECORD);
    assert(c.events[1].content_type == TLS_CT_CHANGE_CIPHER_SPEC);
    assert(c.events[1].offset == 41u);
    assert(c.events[2].type == TLS_EV_ALERT && c.events[2].b == 40u);
    assert(c.events[3].type == TLS_EV_ALERT && c.events[3].b == 0u);
    collector_free(&c);

    assert_chunk_invariant(s.buf, s.len);
    free(s.buf);
    return 0;
}

static int test_handshake_spans_records(void)
{
    stream s;
    stream_init(&s);
    uint8_t body[120];
    for (size_t i = 0; i < sizeof(body); ++i) {
        body[i] = (uint8_t)i;
    }
    uint8_t msg[124];
    msg[0] = 2u;
    msg[1] = 0u;
    msg[2] = 0u;
    msg[3] = 120u;
    memcpy(msg + 4, body, sizeof(body));

    for (size_t off = 0; off < sizeof(msg);) {
        size_t take = 37u;
        if (take > sizeof(msg) - off) {
            take = sizeof(msg) - off;
        }
        put_record(&s, TLS_CT_HANDSHAKE, 0x0303, msg + off, take);
        off += take;
    }

    uint8_t second_body[3] = {9u, 8u, 7u};
    uint8_t second[7];
    second[0] = 11u;
    second[1] = 0u;
    second[2] = 0u;
    second[3] = 3u;
    memcpy(second + 4, second_body, 3);
    put_record(&s, TLS_CT_HANDSHAKE, 0x0303, second, sizeof(second));

    collector c;
    int rc;
    run_once(s.buf, s.len, 1, &c, &rc);
    assert(rc == -1);
    size_t hs_count = 0;
    for (size_t i = 0; i < c.count; ++i) {
        if (c.events[i].type == TLS_EV_HANDSHAKE) {
            if (hs_count == 0u) {
                assert(c.events[i].hs_type == 2u);
                assert(c.events[i].hs_offset == 5u);
                assert(c.events[i].data_len == 120u);
                assert(c.events[i].data[119] == 119u);
            } else {
                assert(c.events[i].hs_type == 11u);
                assert(c.events[i].data_len == 3u);
                assert(c.events[i].data[0] == 9u);
            }
            ++hs_count;
        }
    }
    assert(hs_count == 2u);
    assert(c.events[c.count - 1].type == TLS_EV_ERROR);
    assert(c.events[c.count - 1].err == TLS_ERR_ABRUPT_CLOSE);
    collector_free(&c);

    assert_chunk_invariant(s.buf, s.len);
    free(s.buf);
    return 0;
}

static int test_multiple_handshake_in_one_record(void)
{
    stream s;
    stream_init(&s);
    uint8_t payload[20];
    payload[0] = 4u;
    payload[1] = 0u;
    payload[2] = 0u;
    payload[3] = 4u;
    payload[4] = 1u;
    payload[5] = 2u;
    payload[6] = 3u;
    payload[7] = 4u;
    payload[8] = 12u;
    payload[9] = 0u;
    payload[10] = 0u;
    payload[11] = 8u;
    payload[12] = 0u;
    payload[13] = 0u;
    payload[14] = 0u;
    payload[15] = 1u;
    payload[16] = 5u;
    payload[17] = 6u;
    payload[18] = 7u;
    payload[19] = 8u;
    put_record(&s, TLS_CT_HANDSHAKE, 0x0303, payload, sizeof(payload));

    collector c;
    int rc;
    run_once(s.buf, s.len, 2, &c, &rc);
    assert(rc == -1);
    size_t hs = 0;
    for (size_t i = 0; i < c.count; ++i) {
        if (c.events[i].type == TLS_EV_HANDSHAKE) {
            if (hs == 0u) {
                assert(c.events[i].hs_type == 4u && c.events[i].data_len == 4u);
                assert(c.events[i].hs_offset == 5u);
            } else {
                assert(c.events[i].hs_type == 12u && c.events[i].data_len == 8u);
                assert(c.events[i].hs_offset == 13u);
            }
            ++hs;
        }
    }
    assert(hs == 2u);
    collector_free(&c);
    assert_chunk_invariant(s.buf, s.len);
    free(s.buf);
    return 0;
}

static int test_extension_iterator(void)
{
    uint8_t region[14];
    region[0] = 0u;
    region[1] = 10u;
    region[2] = 0u;
    region[3] = 2u;
    region[4] = 0xAAu;
    region[5] = 0xBBu;
    region[6] = 0u;
    region[7] = 11u;
    region[8] = 0u;
    region[9] = 4u;
    region[10] = 1u;
    region[11] = 2u;
    region[12] = 3u;
    region[13] = 4u;

    tls_ext_iter it;
    tls_extension ext;
    tls_ext_iter_init(&it, region, sizeof(region));
    assert(tls_ext_iter_next(&it, &ext) == 1);
    assert(ext.type == 10u && ext.len == 2u);
    assert(ext.data[0] == 0xAAu && ext.data[1] == 0xBBu);
    assert(tls_ext_iter_next(&it, &ext) == 1);
    assert(ext.type == 11u && ext.len == 4u && ext.data[3] == 4u);
    assert(tls_ext_iter_next(&it, &ext) == 0);

    uint8_t broken[3] = {0u, 1u, 0u};
    tls_ext_iter_init(&it, broken, sizeof(broken));
    assert(tls_ext_iter_next(&it, &ext) == -1);

    uint8_t bad_len[6] = {0u, 1u, 0u, 5u, 1u, 2u};
    tls_ext_iter_init(&it, bad_len, sizeof(bad_len));
    assert(tls_ext_iter_next(&it, &ext) == -1);
    return 0;
}

static int test_alert_dedup_and_malformed(void)
{
    stream s;
    stream_init(&s);
    uint8_t first[6] = {2u, 40u, 2u, 40u, 2u, 70u};
    put_record(&s, TLS_CT_ALERT, 0x0303, first, sizeof(first));
    uint8_t second[4] = {2u, 40u, 2u, 70u};
    put_record(&s, TLS_CT_ALERT, 0x0303, second, sizeof(second));
    uint8_t odd[3] = {2u, 70u, 2u};
    put_record(&s, TLS_CT_ALERT, 0x0303, odd, sizeof(odd));
    uint8_t close[2] = {1u, 0u};
    put_record(&s, TLS_CT_ALERT, 0x0303, close, sizeof(close));

    collector c;
    int rc;
    run_once(s.buf, s.len, 1, &c, &rc);
    size_t alerts = 0;
    int saw_40 = 0;
    int saw_malformed = 0;
    uint64_t malformed_offset = 0u;
    for (size_t i = 0; i < c.count; ++i) {
        if (c.events[i].type == TLS_EV_ALERT) {
            ++alerts;
            if (c.events[i].b == 40u) {
                assert(saw_40 == 0);
                saw_40 = 1;
            }
        } else if (c.events[i].type == TLS_EV_ERROR &&
                   c.events[i].err == TLS_ERR_MALFORMED_ALERT) {
            saw_malformed++;
            malformed_offset = c.events[i].offset;
        }
    }
    assert(alerts == 3u);
    assert(saw_40);
    assert(saw_malformed == 1);
    assert(malformed_offset == 25u);
    assert(rc == 0);
    collector_free(&c);
    assert_chunk_invariant(s.buf, s.len);
    free(s.buf);
    return 0;
}

static int test_bad_version_and_oversized_resync(void)
{
    stream s;
    stream_init(&s);
    uint8_t junk[8];
    memset(junk, 0x7Au, sizeof(junk));
    put_record(&s, TLS_CT_HANDSHAKE, 0x0305, junk, sizeof(junk));

    uint8_t big_payload[16400];
    memset(big_payload, 0xCDu, sizeof(big_payload));
    put_record(&s, TLS_CT_APPLICATION_DATA, 0x0303,
               big_payload, sizeof(big_payload));

    uint8_t hs_body[2] = {0x11u, 0x22u};
    uint8_t hs[6];
    hs[0] = 0u;
    hs[1] = 0u;
    hs[2] = 0u;
    hs[3] = 2u;
    hs[4] = hs_body[0];
    hs[5] = hs_body[1];
    put_record(&s, TLS_CT_HANDSHAKE, 0x0303, hs, sizeof(hs));

    collector c;
    int rc;
    run_once(s.buf, s.len, 3, &c, &rc);
    assert(rc == -1);
    assert(c.events[0].type == TLS_EV_ERROR);
    assert(c.events[0].err == TLS_ERR_BAD_VERSION);
    assert(c.events[0].offset == 1u);
    assert(c.events[1].type == TLS_EV_ERROR);
    assert(c.events[1].err == TLS_ERR_OVERSIZED_RECORD);
    assert(c.events[1].offset == 16u);
    size_t hs_count = 0;
    for (size_t i = 0; i < c.count; ++i) {
        if (c.events[i].type == TLS_EV_HANDSHAKE) {
            assert(c.events[i].data_len == 2u);
            assert(c.events[i].data[0] == 0x11u);
            assert(c.events[i].data[1] == 0x22u);
            ++hs_count;
        }
    }
    assert(hs_count == 1u);
    collector_free(&c);
    assert_chunk_invariant(s.buf, s.len);
    free(s.buf);
    return 0;
}

static int test_truncated_streams(void)
{
    stream full;
    stream_init(&full);
    uint8_t hs_body[40];
    memset(hs_body, 0x33u, sizeof(hs_body));
    uint8_t hs[44];
    hs[0] = 1u;
    hs[1] = 0u;
    hs[2] = 0u;
    hs[3] = 40u;
    memcpy(hs + 4, hs_body, sizeof(hs_body));
    put_record(&full, TLS_CT_HANDSHAKE, 0x0303, hs, sizeof(hs));

    for (size_t cut = 0; cut < full.len; ++cut) {
        collector c;
        int rc;
        run_once(full.buf, cut, -1, &c, &rc);
        assert(rc == -1);
        assert(c.events[c.count - 1].type == TLS_EV_ERROR);
        if (cut == 0u) {
            assert(c.events[c.count - 1].err == TLS_ERR_ABRUPT_CLOSE);
        } else {
            assert(c.events[c.count - 1].err == TLS_ERR_TRUNCATED);
        }
        assert(c.events[c.count - 1].offset == cut);
        for (size_t i = 0; i + 1 < c.count; ++i) {
            assert(c.events[i].type != TLS_EV_ERROR);
        }
        collector_free(&c);
    }
    assert_chunk_invariant(full.buf, full.len - 1u);
    free(full.buf);

    stream half;
    stream_init(&half);
    uint8_t partial_hdr[3] = {TLS_CT_HANDSHAKE, 0x03u, 0x03u};
    stream_put(&half, partial_hdr, sizeof(partial_hdr));
    collector c;
    int rc;
    run_once(half.buf, half.len, 1, &c, &rc);
    assert(rc == -1);
    assert(c.count == 1u);
    assert(c.events[0].err == TLS_ERR_TRUNCATED);
    assert(c.events[0].offset == 3u);
    collector_free(&c);
    assert_chunk_invariant(half.buf, half.len);
    free(half.buf);
    return 0;
}

static int test_oversized_handshake(void)
{
    stream s;
    stream_init(&s);
    uint8_t hdr[4] = {1u, 0x00u, 0x40u, 0x01u};
    uint8_t payload[TLS_RECORD_MAX_PAYLOAD];
    memcpy(payload, hdr, sizeof(hdr));
    memset(payload + sizeof(hdr), 0x55u, sizeof(payload) - sizeof(hdr));
    put_record(&s, TLS_CT_HANDSHAKE, 0x0303, payload, sizeof(payload));

    uint8_t follow[1] = {0xAAu};
    put_record(&s, TLS_CT_CHANGE_CIPHER_SPEC, 0x0303, follow, 1);

    collector c;
    int rc;
    run_once(s.buf, s.len, 7, &c, &rc);
    assert(rc == -1);
    int saw_oversized = 0;
    int saw_ccs = 0;
    for (size_t i = 0; i < c.count; ++i) {
        if (c.events[i].type == TLS_EV_ERROR &&
            c.events[i].err == TLS_ERR_OVERSIZED_HANDSHAKE) {
            assert(saw_oversized == 0);
            assert(c.events[i].offset == 6u);
            saw_oversized = 1;
        }
        if (c.events[i].type == TLS_EV_RECORD &&
            c.events[i].content_type == TLS_CT_CHANGE_CIPHER_SPEC) {
            saw_ccs = 1;
        }
        assert(c.events[i].type != TLS_EV_HANDSHAKE);
    }
    assert(saw_oversized && saw_ccs);
    collector_free(&c);
    assert_chunk_invariant(s.buf, s.len);
    free(s.buf);
    return 0;
}

static int test_recovery_after_delay(void)
{
    stream s;
    stream_init(&s);
    uint8_t a[2] = {1u, 2u};
    put_record(&s, TLS_CT_CHANGE_CIPHER_SPEC, 0x0303, a, sizeof(a));
    uint8_t b[1] = {3u};
    put_record(&s, TLS_CT_CHANGE_CIPHER_SPEC, 0x0303, b, 1);

    tls_parser *p = (tls_parser *)malloc(tls_parser_size());
    assert(p != NULL);
    collector c;
    memset(&c, 0, sizeof(c));
    tls_parser_init(p, collect_cb, &c);

    size_t split = 7u;
    assert(tls_parser_feed(p, s.buf, split) == 0);
    assert(tls_parser_bytes_consumed(p) == split);
    assert(tls_parser_feed(p, s.buf + split, s.len - split) == 0);
    assert(tls_parser_finish(p) == -1);

    int records = 0;
    for (size_t i = 0; i < c.count; ++i) {
        if (c.events[i].type == TLS_EV_RECORD) {
            ++records;
        }
    }
    assert(records == 2u);
    assert(c.events[c.count - 1].err == TLS_ERR_ABRUPT_CLOSE);
    collector_free(&c);
    free(p);
    free(s.buf);
    return 0;
}

static int abort_cb(const tls_event *ev, void *user_data)
{
    (void)ev;
    int *counter = (int *)user_data;
    ++*counter;
    return *counter >= 3 ? 1 : 0;
}

static int test_edge_cases(void)
{
    stream s;
    stream_init(&s);
    put_record(&s, TLS_CT_CHANGE_CIPHER_SPEC, 0x0303, NULL, 0);
    uint8_t empty_hs[4] = {20u, 0u, 0u, 0u};
    put_record(&s, TLS_CT_HANDSHAKE, 0x0303, empty_hs, sizeof(empty_hs));

    uint8_t exact[8];
    exact[0] = 5u;
    exact[1] = 0u;
    exact[2] = 0u;
    exact[3] = 4u;
    exact[4] = 0xDEu;
    exact[5] = 0xADu;
    exact[6] = 0xBEu;
    exact[7] = 0xEFu;
    put_record(&s, TLS_CT_HANDSHAKE, 0x0303, exact, sizeof(exact));

    uint8_t odd_alert[1] = {2u};
    put_record(&s, TLS_CT_ALERT, 0x0303, odd_alert, 1);
    uint8_t pair_alert[2] = {2u, 10u};
    put_record(&s, TLS_CT_ALERT, 0x0303, pair_alert, 2);
    uint8_t close_alert[2] = {1u, 0u};
    put_record(&s, TLS_CT_ALERT, 0x0303, close_alert, 2);

    collector c;
    int rc;
    run_once(s.buf, s.len, 1, &c, &rc);
    assert(rc == 0);
    size_t hs_count = 0;
    size_t alert_count = 0;
    size_t record_count = 0;
    size_t malformed_count = 0;
    for (size_t i = 0; i < c.count; ++i) {
        if (c.events[i].type == TLS_EV_HANDSHAKE) {
            if (hs_count == 0u) {
                assert(c.events[i].hs_type == 20u);
                assert(c.events[i].data_len == 0u);
            } else {
                assert(c.events[i].hs_type == 5u);
                assert(c.events[i].data_len == 4u);
                assert(c.events[i].data[0] == 0xDEu);
            }
            ++hs_count;
        } else if (c.events[i].type == TLS_EV_ALERT) {
            if (alert_count == 0u) {
                assert(c.events[i].a == 2u && c.events[i].b == 10u);
            } else {
                assert(c.events[i].a == 1u && c.events[i].b == 0u);
            }
            ++alert_count;
        } else if (c.events[i].type == TLS_EV_ERROR &&
                   c.events[i].err == TLS_ERR_MALFORMED_ALERT) {
            ++malformed_count;
        } else if (c.events[i].type == TLS_EV_RECORD) {
            ++record_count;
        }
    }
    assert(hs_count == 2u);
    assert(alert_count == 2u);
    assert(record_count == 1u);
    assert(malformed_count == 1u);
    collector_free(&c);
    assert_chunk_invariant(s.buf, s.len);
    free(s.buf);

    uint8_t plain[6] = {TLS_CT_CHANGE_CIPHER_SPEC, 3u, 3u, 0u, 1u, 1u};
    int abort_counter = 0;
    tls_parser *p = (tls_parser *)malloc(tls_parser_size());
    tls_parser_init(p, abort_cb, &abort_counter);
    int feed_rc = 0;
    for (int i = 0; i < 5; ++i) {
        feed_rc = tls_parser_feed(p, plain, sizeof(plain));
        if (feed_rc != 0) {
            break;
        }
    }
    assert(feed_rc != 0);
    assert(tls_parser_fatal(p));
    assert(tls_parser_error(p) == TLS_ERR_CALLBACK_ABORTED);
    assert(abort_counter == 3);
    free(p);

    tls_parser *reused = (tls_parser *)malloc(tls_parser_size());
    collector reused_c;
    memset(&reused_c, 0, sizeof(reused_c));
    tls_parser_init(reused, collect_cb, &reused_c);
    assert(tls_parser_feed(reused, plain, sizeof(plain)) == 0);
    tls_parser_reset(reused);
    assert(tls_parser_bytes_consumed(reused) == 0u);
    assert(!tls_parser_fatal(reused));
    assert(tls_parser_feed(reused, plain, sizeof(plain)) == 0);
    assert(tls_parser_bytes_consumed(reused) == sizeof(plain));
    assert(tls_parser_finish(reused) == -1);
    assert(tls_parser_error(reused) == TLS_ERR_ABRUPT_CLOSE);
    collector_free(&reused_c);
    free(reused);
    return 0;
}

int main(void)
{
    srand(12345u);
    test_basic_records_and_offsets();
    test_handshake_spans_records();
    test_multiple_handshake_in_one_record();
    test_extension_iterator();
    test_alert_dedup_and_malformed();
    test_bad_version_and_oversized_resync();
    test_truncated_streams();
    test_oversized_handshake();
    test_recovery_after_delay();
    test_edge_cases();
    printf("all parser tests passed\n");
    return 0;
}
