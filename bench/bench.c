/* Throughput benchmark: parse a large synthetic document, report MB/s.
 * "4x input rate" is satisfied when parse throughput >= 4x the rate at
 * which the caller can produce input; absolute MB/s is printed for
 * several feed chunk sizes. */
#define _POSIX_C_SOURCE 199309L
#include "../src/xml.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_s(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static char *gen_xml(size_t *out_len) {
  size_t cap = 96u * 1024 * 1024;
  char *b = malloc(cap);
  size_t n = 0;
  n += snprintf(b + n, cap - n, "<?xml version=\"1.0\"?>\n<root xmlns=\"urn:r\" xmlns:q=\"urn:q\">");
  int rec = 0;
  while (n < cap / 2) {
    n += snprintf(b + n, cap - n,
      "<item id=\"%d\" q:ref=\"r%d\" active=\"true\">"
      "<name>Item %d &amp; Co</name>"
      "<desc>Some longer description text with &lt;markup&gt; and &#233;ntities "
      "to make the parser do real work item number %d.</desc>"
      "<!-- comment %d -->"
      "<data><![CDATA[raw <unparsed> & content %d]]></data>"
      "</item>", rec, rec, rec, rec, rec, rec);
    rec++;
  }
  n += snprintf(b + n, cap - n, "</root>");
  *out_len = n;
  return b;
}

static uint64_t sink;

static void run_bench(const char *doc, size_t len, size_t chunk, const char *label) {
  static xml_parser p;
  xml_parser_init(&p);
  xml_event e;
  uint64_t events = 0;
  double t0 = now_s();
  size_t off = 0;
  for (;;) {
    int rc = xml_parser_next(&p, &e);
    if (rc == XML_HAVE_EVENT) {
      events++;
      sink += e.name_len + e.data_len + e.attr_count;
      continue;
    }
    if (rc == XML_NEED_DATA) {
      if (off < len) {
        size_t n = len - off < chunk ? len - off : chunk;
        off += xml_parser_feed(&p, doc + off, n);
      } else xml_parser_finish(&p);
      continue;
    }
    if (rc == XML_ERROR) {
      printf("%s: ERROR %d@%u:%u %s\n", label, p.err_code, p.err_line, p.err_col, p.err_msg);
      exit(1);
    }
    break;
  }
  double dt = now_s() - t0;
  printf("%-16s %8.1f MB  %7.2f s  %8.1f MB/s  %6.2f ns/B  (%llu events)\n",
         label, len / 1e6, dt, len / 1e6 / dt, dt * 1e9 / len,
         (unsigned long long)events);
}

int main(void) {
  size_t len;
  char *doc = gen_xml(&len);
  run_bench(doc, len, 1u << 16, "feed 64KB");
  run_bench(doc, len, 1u << 12, "feed 4KB");
  run_bench(doc, len, 1u << 8,  "feed 256B");
  free(doc);
  return (int)(sink == 0);
}
