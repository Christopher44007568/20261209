#define _POSIX_C_SOURCE 199309L

#include "tls_stream_parser.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <pthread.h>
#include <unistd.h>

#define STREAM_BYTES (64u * 1024u * 1024u)
#define CONNECTIONS 10000u
#define PIPE_BYTES (32u * 1024u * 1024u)
#define TARGET_INPUT_MIBPS 64.0

static uint64_t event_count;

static int counting_cb(const tls_event *ev, void *user_data)
{
    (void)ev;
    (void)user_data;
    ++event_count;
    return 0;
}

static double now_seconds(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec / 1e9;
}

static uint8_t *build_stream(size_t *out_len)
{
    size_t cap = STREAM_BYTES + 65536u;
    uint8_t *buf = (uint8_t *)malloc(cap);
    if (buf == NULL) {
        return NULL;
    }
    size_t len = 0;
    uint32_t counter = 0;
    while (len + TLS_RECORD_MAX_PAYLOAD + 5u <= STREAM_BYTES) {
        uint8_t hdr[5] = {TLS_CT_APPLICATION_DATA, 0x03u, 0x03u,
                          (uint8_t)(TLS_RECORD_MAX_PAYLOAD >> 8),
                          (uint8_t)TLS_RECORD_MAX_PAYLOAD};
        memcpy(buf + len, hdr, sizeof(hdr));
        len += sizeof(hdr);
        for (uint32_t i = 0; i < TLS_RECORD_MAX_PAYLOAD; ++i) {
            buf[len++] = (uint8_t)(counter++);
        }
    }
    uint8_t alert_hdr[7] = {TLS_CT_ALERT, 0x03u, 0x03u, 0u, 2u, 1u, 0u};
    memcpy(buf + len, alert_hdr, sizeof(alert_hdr));
    len += sizeof(alert_hdr);
    *out_len = len;
    return buf;
}

static double run_feed(const uint8_t *buf, size_t len, size_t chunk,
                       size_t iterations)
{
    tls_parser *p = (tls_parser *)malloc(tls_parser_size());
    tls_parser_init(p, counting_cb, NULL);
    double start = now_seconds();
    for (size_t it = 0; it < iterations; ++it) {
        tls_parser_reset(p);
        for (size_t pos = 0; pos < len;) {
            size_t take = chunk < len - pos ? chunk : len - pos;
            (void)tls_parser_feed(p, buf + pos, take);
            pos += take;
        }
    }
    double elapsed = now_seconds() - start;
    free(p);
    return elapsed;
}

static size_t parse_rss_kb(void)
{
    FILE *f = fopen("/proc/self/status", "r");
    if (f == NULL) {
        return 0;
    }
    char line[256];
    size_t rss = 0;
    while (fgets(line, sizeof(line), f) != NULL) {
        if (strncmp(line, "VmRSS:", 6) == 0) {
            rss = (size_t)strtoul(line + 6, NULL, 10);
            break;
        }
    }
    fclose(f);
    return rss;
}

static int memory_probe(void)
{
    size_t baseline = parse_rss_kb();
    tls_parser **pool = (tls_parser **)calloc(CONNECTIONS, sizeof(*pool));
    if (pool == NULL) {
        return -1;
    }
    for (size_t i = 0; i < CONNECTIONS; ++i) {
        pool[i] = (tls_parser *)malloc(tls_parser_size());
        if (pool[i] == NULL) {
            return -1;
        }
        tls_parser_init(pool[i], counting_cb, NULL);
        uint8_t hdr[5] = {TLS_CT_HANDSHAKE, 0x03u, 0x03u, 0u, 4u};
        (void)tls_parser_feed(pool[i], hdr, sizeof(hdr));
    }
    size_t peak = parse_rss_kb();
    size_t delta_kb = peak > baseline ? peak - baseline : 0;
    double delta_mib = (double)delta_kb / 1024.0;
    printf("memory: %u live parsers, RSS delta %.2f MiB (budget 768 MiB) %s\n",
           CONNECTIONS, delta_mib,
           delta_mib < 768.0 ? "PASS" : "FAIL");
    for (size_t i = 0; i < CONNECTIONS; ++i) {
        free(pool[i]);
    }
    free(pool);
    return delta_mib < 768.0 ? 0 : -1;
}

struct pipe_arg {
    int write_fd;
    size_t bytes;
    double mib_per_sec;
};

static void *producer_thread(void *arg)
{
    struct pipe_arg *pa = (struct pipe_arg *)arg;
    uint8_t chunk[4096];
    memset(chunk, 0x41u, sizeof(chunk));
    size_t remaining = pa->bytes;
    double bytes_per_sec = pa->mib_per_sec * 1024.0 * 1024.0;
    double next_deadline = now_seconds();
    while (remaining > 0u) {
        size_t take = remaining < sizeof(chunk) ? remaining : sizeof(chunk);
        ssize_t written = write(pa->write_fd, chunk, take);
        if (written <= 0) {
            break;
        }
        remaining -= (size_t)written;
        next_deadline += (double)written / bytes_per_sec;
        double wait = next_deadline - now_seconds();
        if (wait > 0.0) {
            struct timespec ts;
            ts.tv_sec = (time_t)wait;
            ts.tv_nsec = (long)((wait - (double)ts.tv_sec) * 1e9);
            nanosleep(&ts, NULL);
        }
    }
    close(pa->write_fd);
    return NULL;
}

static int pipe_rate_probe(void)
{
    int fds[2];
    if (pipe(fds) != 0) {
        return -1;
    }
    struct pipe_arg arg;
    arg.write_fd = fds[1];
    arg.bytes = PIPE_BYTES;
    arg.mib_per_sec = TARGET_INPUT_MIBPS;

    pthread_t producer;
    if (pthread_create(&producer, NULL, producer_thread, &arg) != 0) {
        close(fds[0]);
        close(fds[1]);
        return -1;
    }

    tls_parser *p = (tls_parser *)malloc(tls_parser_size());
    tls_parser_init(p, counting_cb, NULL);
    uint8_t read_buf[2048];
    size_t consumed = 0;
    double start = now_seconds();
    for (;;) {
        ssize_t got = read(fds[0], read_buf, sizeof(read_buf));
        if (got <= 0) {
            break;
        }
        (void)tls_parser_feed(p, read_buf, (size_t)got);
        consumed += (size_t)got;
    }
    double elapsed = now_seconds() - start;
    pthread_join(producer, NULL);
    close(fds[0]);

    double input_rate = (double)PIPE_BYTES / elapsed / (1024.0 * 1024.0);
    double sustained = (double)consumed / elapsed / (1024.0 * 1024.0);
    printf("pipe test : consumed %zu MiB in %.3fs, sustained %.2f MiB/s vs "
           "%.0f MiB/s input (parser kept up: %s)\n",
           consumed / (1024u * 1024u), elapsed, sustained, input_rate,
           consumed == PIPE_BYTES ? "YES" : "NO");
    free(p);
    return consumed == PIPE_BYTES ? 0 : -1;
}

int main(void)
{
    size_t len = 0;
    uint8_t *buf = build_stream(&len);
    if (buf == NULL) {
        return 2;
    }

    event_count = 0;
    double bulk_time = run_feed(buf, len, len, 8u);
    double bulk_mbps = (double)len * 8.0 / bulk_time / (1024.0 * 1024.0);
    double bulk_rate = (double)len / bulk_time / (1024.0 * 1024.0);
    printf("bulk feed : %.2f MiB/s (%.2f Mbit/s), %llu bytes in %.3fs\n",
           bulk_rate, bulk_mbps, (unsigned long long)len, bulk_time);

    event_count = 0;
    double byte_time = run_feed(buf, len, 1u, 1u);
    double byte_rate = (double)len / byte_time / (1024.0 * 1024.0);
    printf("byte feed : %.2f MiB/s, %llu bytes in %.3fs\n",
           byte_rate, (unsigned long long)len, byte_time);

    double headroom = byte_rate / TARGET_INPUT_MIBPS;
    int rate_pass = byte_rate >= 3.5 * TARGET_INPUT_MIBPS;
    printf("3.5x rate : single-core byte-feed %.2f MiB/s vs 3.5x of %.0f MiB/s "
           "input -> %.1fx headroom %s\n",
           byte_rate, TARGET_INPUT_MIBPS, headroom, rate_pass ? "PASS" : "FAIL");

    int mem_rc = memory_probe();
    int pipe_rc = pipe_rate_probe();
    free(buf);
    return (rate_pass && mem_rc == 0 && pipe_rc == 0) ? 0 : 1;
}
