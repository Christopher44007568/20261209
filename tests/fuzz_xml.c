/* Randomized self-consistency fuzz: for random (often invalid) documents,
 * the parse result (events, error code/position) must be identical for
 * every chunking. Run under ASan/UBSan for memory safety. */
#include "../src/xml.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint64_t rng_state = 0x9e3779b97f4a7c15ull;
static uint64_t rng(void) {
  uint64_t z = (rng_state += 0x9e3779b97f4a7c15ull);
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
  return z ^ (z >> 31);
}

/* fingerprint of the full parse result */
static uint64_t parse_fp(const char *doc, size_t len, size_t chunk,
                         int *final, int *errc, uint32_t *errl, uint32_t *errcol) {
  static xml_parser p;
  xml_parser_init(&p);
  xml_event e;
  uint64_t h = 1469598103934665603ull;
  size_t off = 0;
  for (;;) {
    int rc = xml_parser_next(&p, &e);
    if (rc == XML_HAVE_EVENT) {
      const char *fields[] = { e.name, e.prefix, e.ns_uri, e.data };
      uint32_t lens[] = { e.name_len, e.prefix_len, e.ns_uri_len, e.data_len };
      h = (h ^ (uint64_t)e.type) * 1099511628211ull;
      h = (h ^ ((uint64_t)e.line << 32 | e.col)) * 1099511628211ull;
      for (int f = 0; f < 4; f++)
        for (uint32_t k = 0; k < lens[f]; k++)
          h = (h ^ (unsigned char)fields[f][k]) * 1099511628211ull;
      for (uint32_t a = 0; a < e.attr_count; a++) {
        const xml_attr *A = &e.attrs[a];
        const char *af[] = { A->name, A->prefix, A->ns_uri, A->value };
        uint32_t al[] = { A->name_len, A->prefix_len, A->ns_uri_len, A->value_len };
        for (int f = 0; f < 4; f++)
          for (uint32_t k = 0; k < al[f]; k++)
            h = (h ^ (unsigned char)af[f][k]) * 1099511628211ull;
      }
      continue;
    }
    if (rc == XML_NEED_DATA) {
      if (off < len) {
        size_t n = len - off < chunk ? len - off : chunk;
        off += xml_parser_feed(&p, doc + off, n);
      } else xml_parser_finish(&p);
      continue;
    }
    *final = rc;
    *errc = p.err_code; *errl = p.err_line; *errcol = p.err_col;
    return h ^ ((uint64_t)rc * 0x100000001b3ull);
  }
}

static const char pieces[][16] = {
  "<a>", "</a>", "<b x='1'>", "</b>", "<c/>", "text", "&amp;", "&bad;",
  "<![CDATA[", "]]>", "<!--", "-->", "<!--c-->", "<?pi d?>", "<!DOCTYPE d>",
  "<p:a>", "</p:a>", "xmlns='u'", "xmlns:p='u'", "<", ">", "&", "]]", "--",
  "'", "\"", "=", "\n", "\r\n", " ", "<a", "a>", "<?", "?>", "<!", "![CDATA[",
  "&#65;", "&#xZZ;", "<a></b>", "x\x01y", "</>", "< a>", ":"
};

int main(void) {
  int fails = 0;
  for (int iter = 0; iter < 3000; iter++) {
    char doc[2048];
    size_t len = 0;
    int np = 1 + (int)(rng() % 24);
    for (int k = 0; k < np && len < sizeof(doc) - 20; k++) {
      const char *pc = pieces[rng() % (sizeof pieces / sizeof *pieces)];
      size_t pl = strlen(pc);
      memcpy(doc + len, pc, pl);
      len += pl;
    }
    int f0, e0; uint32_t l0, c0;
    uint64_t h0 = parse_fp(doc, len, len ? len : 1, &f0, &e0, &l0, &c0);
    for (size_t chunk = 1; chunk <= 17; chunk += 4) {
      int f1, e1; uint32_t l1, c1;
      uint64_t h1 = parse_fp(doc, len, chunk, &f1, &e1, &l1, &c1);
      if (h0 != h1 || f0 != f1 || e0 != e1 || l0 != l1 || c0 != c1) {
        fails++;
        printf("MISMATCH iter=%d chunk=%zu doc='%.*s'\n", iter, chunk, (int)len, doc);
        if (fails > 5) return 1;
      }
    }
  }
  printf("fuzz: %s (%d mismatches)\n", fails ? "FAIL" : "OK", fails);
  return fails ? 1 : 0;
}
