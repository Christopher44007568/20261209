#include "../src/xml.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int failures = 0, checks = 0;

#define CHECK(cond, ...) do { \
  checks++; \
  if (!(cond)) { failures++; \
    printf("FAIL %s:%d: ", __FILE__, __LINE__); \
    printf(__VA_ARGS__); printf("\n"); } \
} while (0)

typedef struct {
  xml_event_type type;
  uint32_t line, col;
  char name[128], prefix[64], ns_uri[300], data[4096];
  uint32_t nattr;
  struct { char name[128], prefix[64], ns_uri[300], value[1024]; } attrs[XML_MAX_ATTRS];
} rec_evt;

typedef struct {
  rec_evt evts[2048];
  uint32_t n;
  int final;             /* XML_DONE or XML_ERROR */
  int err_code;
  uint32_t err_line, err_col;
} rec;

static void cp(char *dst, uint32_t cap, const char *s, uint32_t n) {
  if (!s) { dst[0] = 0; return; }
  if (n >= cap) n = cap - 1;
  memcpy(dst, s, n); dst[n] = 0;
}

/* parse doc in chunks of `chunk` bytes, recording all events */
static void run(const char *doc, size_t len, size_t chunk, rec *r) {
  static xml_parser p;
  xml_parser_init(&p);
  xml_event e;
  r->n = 0; r->final = 0; r->err_code = 0;
  r->err_line = r->err_col = 0;
  size_t off = 0;
  for (;;) {
    int rc = xml_parser_next(&p, &e);
    if (rc == XML_HAVE_EVENT) {
      rec_evt *re = &r->evts[r->n++];
      re->type = e.type; re->line = e.line; re->col = e.col;
      cp(re->name, sizeof re->name, e.name, e.name_len);
      cp(re->prefix, sizeof re->prefix, e.prefix, e.prefix_len);
      cp(re->ns_uri, sizeof re->ns_uri, e.ns_uri, e.ns_uri_len);
      cp(re->data, sizeof re->data, e.data, e.data_len);
      re->nattr = e.attr_count;
      for (uint32_t k = 0; k < e.attr_count; k++) {
        cp(re->attrs[k].name, 128, e.attrs[k].name, e.attrs[k].name_len);
        cp(re->attrs[k].prefix, 64, e.attrs[k].prefix, e.attrs[k].prefix_len);
        cp(re->attrs[k].ns_uri, 300, e.attrs[k].ns_uri, e.attrs[k].ns_uri_len);
        cp(re->attrs[k].value, 1024, e.attrs[k].value, e.attrs[k].value_len);
      }
      continue;
    }
    if (rc == XML_NEED_DATA) {
      if (off < len) {
        size_t n = len - off < chunk ? len - off : chunk;
        size_t got = xml_parser_feed(&p, doc + off, n);
        if (got == 0 && p.err_code == XML_E_NONE) { rc = XML_ERROR; }
        off += got;
        if (rc != XML_ERROR) continue;
      } else {
        xml_parser_finish(&p);
        continue;
      }
    }
    if (rc == XML_ERROR) {
      r->final = XML_ERROR;
      r->err_code = p.err_code;
      r->err_line = p.err_line;
      r->err_col = p.err_col;
      return;
    }
    r->final = rc; /* XML_DONE */
    return;
  }
}

static int evt_eq(const rec_evt *a, const rec_evt *b) {
  if (a->type != b->type || a->line != b->line || a->col != b->col) return 0;
  if (strcmp(a->name, b->name) || strcmp(a->prefix, b->prefix) ||
      strcmp(a->ns_uri, b->ns_uri) || strcmp(a->data, b->data)) return 0;
  if (a->nattr != b->nattr) return 0;
  for (uint32_t k = 0; k < a->nattr; k++)
    if (strcmp(a->attrs[k].name, b->attrs[k].name) ||
        strcmp(a->attrs[k].prefix, b->attrs[k].prefix) ||
        strcmp(a->attrs[k].ns_uri, b->attrs[k].ns_uri) ||
        strcmp(a->attrs[k].value, b->attrs[k].value)) return 0;
  return 1;
}

/* the central integrity property: identical result for every chunking */
static void check_chunk_invariant(const char *label, const char *doc) {
  size_t len = strlen(doc);
  rec *ref = calloc(1, sizeof *ref), *r = calloc(1, sizeof *r);
  run(doc, len, len ? len : 1, ref);
  static const size_t chunks[] = { 1, 2, 3, 5, 7, 13, 64, 1024 };
  for (size_t c = 0; c < sizeof chunks / sizeof *chunks; c++) {
    memset(r, 0, sizeof *r);
    run(doc, len, chunks[c], r);
    char ok = r->final == ref->final && r->n == ref->n &&
              r->err_code == ref->err_code && r->err_line == ref->err_line &&
              r->err_col == ref->err_col;
    for (uint32_t k = 0; ok && k < ref->n; k++) ok = evt_eq(&ref->evts[k], &r->evts[k]);
    CHECK(ok, "%s: chunk=%zu differs (final %d/%d evts %u/%u err %d@%u:%u vs %d@%u:%u)",
          label, chunks[c], r->final, ref->final, r->n, ref->n,
          r->err_code, r->err_line, r->err_col,
          ref->err_code, ref->err_line, ref->err_col);
  }
  free(ref); free(r);
}

/* ---- semantic tests on specific documents ---- */

static void test_simple(void) {
  rec *r = calloc(1, sizeof *r);
  run("<a>hi</a>", 9, 9, r);
  CHECK(r->final == XML_DONE && r->n == 3, "simple: final=%d n=%u", r->final, r->n);
  CHECK(r->evts[0].type == XML_EVT_START_ELEMENT && !strcmp(r->evts[0].name, "a"),
        "simple: start");
  CHECK(r->evts[1].type == XML_EVT_TEXT && !strcmp(r->evts[1].data, "hi"),
        "simple: text '%s'", r->evts[1].data);
  CHECK(r->evts[2].type == XML_EVT_END_ELEMENT && !strcmp(r->evts[2].name, "a"),
        "simple: end");
  CHECK(r->evts[0].line == 1 && r->evts[0].col == 1, "simple: pos %u:%u",
        r->evts[0].line, r->evts[0].col);
  CHECK(r->evts[2].line == 1 && r->evts[2].col == 6, "simple: end pos %u:%u",
        r->evts[2].line, r->evts[2].col);
  free(r);
}

static void test_attrs_entities(void) {
  rec *r = calloc(1, sizeof *r);
  const char *doc = "<a x=\"1&amp;2\" y='&lt;&#65;'>t&#x42;xt]]&gt;</a>";
  run(doc, strlen(doc), 4096, r);
  CHECK(r->final == XML_DONE, "attrs: final=%d err=%d@%u:%u", r->final,
        r->err_code, r->err_line, r->err_col);
  CHECK(r->n == 3 && r->evts[0].nattr == 2, "attrs: n=%u na=%u", r->n, r->evts[0].nattr);
  CHECK(!strcmp(r->evts[0].attrs[0].name, "x") &&
        !strcmp(r->evts[0].attrs[0].value, "1&2"), "attrs: x='%s'", r->evts[0].attrs[0].value);
  CHECK(!strcmp(r->evts[0].attrs[1].value, "<A"), "attrs: y='%s'", r->evts[0].attrs[1].value);
  CHECK(!strcmp(r->evts[1].data, "tBxt]]>"), "attrs: text='%s'", r->evts[1].data);
  free(r);
}

static void test_cdata_comment(void) {
  rec *r = calloc(1, sizeof *r);
  const char *doc = "<a><![CDATA[raw <> & ] ]x]]><!-- c- -->done</a>";
  run(doc, strlen(doc), 4096, r);
  CHECK(r->final == XML_DONE, "cdata: final=%d err=%d@%u:%u", r->final,
        r->err_code, r->err_line, r->err_col);
  CHECK(r->n == 5, "cdata: n=%u", r->n);
  CHECK(r->evts[1].type == XML_EVT_CDATA && !strcmp(r->evts[1].data, "raw <> & ] ]x"),
        "cdata: data='%s'", r->evts[1].data);
  CHECK(r->evts[2].type == XML_EVT_COMMENT && !strcmp(r->evts[2].data, " c- "),
        "cdata: comment='%s'", r->evts[2].data);
  CHECK(r->evts[3].type == XML_EVT_TEXT && !strcmp(r->evts[3].data, "done"),
        "cdata: text='%s'", r->evts[3].data);
  free(r);
}

static void test_namespaces(void) {
  rec *r = calloc(1, sizeof *r);
  const char *doc = "<r xmlns=\"urn:d\" xmlns:p=\"urn:p\"><p:c p:a=\"v\" a=\"w\"/></r>";
  run(doc, strlen(doc), 4096, r);
  CHECK(r->final == XML_DONE, "ns: final=%d err=%d@%u:%u", r->final,
        r->err_code, r->err_line, r->err_col);
  /* START_NS x2, START r, START_NS? no - decls on r only, then p:c self-closing */
  CHECK(r->n == 8, "ns: n=%u", r->n);
  CHECK(r->evts[0].type == XML_EVT_START_NS && !strcmp(r->evts[0].prefix, "") &&
        !strcmp(r->evts[0].ns_uri, "urn:d"), "ns: decl default");
  CHECK(r->evts[1].type == XML_EVT_START_NS && !strcmp(r->evts[1].prefix, "p") &&
        !strcmp(r->evts[1].ns_uri, "urn:p"), "ns: decl p");
  CHECK(r->evts[2].type == XML_EVT_START_ELEMENT && !strcmp(r->evts[2].name, "r") &&
        !strcmp(r->evts[2].ns_uri, "urn:d"), "ns: r uri='%s'", r->evts[2].ns_uri);
  CHECK(r->evts[3].type == XML_EVT_START_ELEMENT && !strcmp(r->evts[3].name, "c") &&
        !strcmp(r->evts[3].prefix, "p") && !strcmp(r->evts[3].ns_uri, "urn:p"),
        "ns: p:c uri='%s'", r->evts[3].ns_uri);
  CHECK(r->evts[3].nattr == 2 && !strcmp(r->evts[3].attrs[0].ns_uri, "urn:p") &&
        !strcmp(r->evts[3].attrs[1].ns_uri, ""), "ns: attr uris '%s' '%s'",
        r->evts[3].attrs[0].ns_uri, r->evts[3].attrs[1].ns_uri);
  CHECK(r->evts[4].type == XML_EVT_END_ELEMENT && !strcmp(r->evts[4].name, "c"), "ns: end c");
  CHECK(r->evts[5].type == XML_EVT_END_ELEMENT && !strcmp(r->evts[5].name, "r"), "ns: end r");
  CHECK(r->evts[6].type == XML_EVT_END_NS && !strcmp(r->evts[6].prefix, ""), "ns: end default");
  CHECK(r->evts[7].type == XML_EVT_END_NS && !strcmp(r->evts[7].prefix, "p"), "ns: end p");
  free(r);
}

static void test_ns_scope(void) {
  rec *r = calloc(1, sizeof *r);
  const char *doc = "<a xmlns:p=\"u1\"><b><c p:x=\"1\"/></b><d xmlns:p=\"u2\"><p:e/></d></a>";
  run(doc, strlen(doc), 4096, r);
  CHECK(r->final == XML_DONE, "scope: final=%d err=%d@%u:%u", r->final,
        r->err_code, r->err_line, r->err_col);
  /* find p:e start, check uri u2 */
  const char *uri = NULL;
  for (uint32_t k = 0; k < r->n; k++)
    if (r->evts[k].type == XML_EVT_START_ELEMENT && !strcmp(r->evts[k].name, "e"))
      uri = r->evts[k].ns_uri;
  CHECK(uri && !strcmp(uri, "u2"), "scope: p:e uri='%s'", uri ? uri : "(null)");
  free(r);
}

static void test_pi_doctype(void) {
  rec *r = calloc(1, sizeof *r);
  const char *doc =
    "<?xml version=\"1.0\"?>\n"
    "<!DOCTYPE greeting [ <!ELEMENT greeting (#PCDATA)> ]>\n"
    "<?pi some data?>\n"
    "<greeting>Hello</greeting>\n"
    "<!--tail-->";
  run(doc, strlen(doc), 4096, r);
  CHECK(r->final == XML_DONE, "pi: final=%d err=%d@%u:%u", r->final,
        r->err_code, r->err_line, r->err_col);
  CHECK(r->evts[0].type == XML_EVT_PI && !strcmp(r->evts[0].name, "xml"), "pi: decl");
  int saw_pi = 0, saw_root = 0;
  for (uint32_t k = 0; k < r->n; k++) {
    if (r->evts[k].type == XML_EVT_PI && !strcmp(r->evts[k].name, "pi") &&
        !strcmp(r->evts[k].data, "some data")) saw_pi = 1;
    if (r->evts[k].type == XML_EVT_START_ELEMENT &&
        !strcmp(r->evts[k].name, "greeting")) saw_root = 1;
  }
  CHECK(saw_pi && saw_root, "pi: saw_pi=%d saw_root=%d", saw_pi, saw_root);
  free(r);
}

static void test_deep(void) {
  static char doc[100 * 12 + 16];
  char *w = doc;
  for (int k = 0; k < 100; k++) w += sprintf(w, "<n%d>", k);
  w += sprintf(w, "x");
  for (int k = 99; k >= 0; k--) w += sprintf(w, "</n%d>", k);
  rec *r = calloc(1, sizeof *r);
  run(doc, strlen(doc), 1, r); /* byte-by-byte */
  CHECK(r->final == XML_DONE, "deep: final=%d err=%d@%u:%u", r->final,
        r->err_code, r->err_line, r->err_col);
  CHECK(r->n == 201, "deep: n=%u", r->n);
  free(r);
}

/* ---- error position tests ---- */

static void expect_err(const char *label, const char *doc, int code,
                       uint32_t line, uint32_t col) {
  rec *r = calloc(1, sizeof *r);
  run(doc, strlen(doc), 4096, r);
  CHECK(r->final == XML_ERROR && r->err_code == code &&
        r->err_line == line && r->err_col == col,
        "%s: got err=%d@%u:%u want %d@%u:%u", label,
        r->err_code, r->err_line, r->err_col, code, line, col);
  free(r);
  check_chunk_invariant(label, doc);
}

static void test_errors(void) {
  expect_err("mismatch", "<a><b></a>", XML_E_MISMATCH, 1, 7);
  expect_err("unclosed-elem", "<a><b>", XML_E_UNCLOSED, 1, 7);
  expect_err("unclosed-tag", "<a><b", XML_E_UNCLOSED, 1, 4);
  expect_err("unclosed-comment", "<a><!-- x", XML_E_UNCLOSED, 1, 4);
  expect_err("bad-entity", "<a>&foo;</a>", XML_E_ENTITY, 1, 4);
  expect_err("bad-charref", "<a>&#xD800;</a>", XML_E_ENTITY, 1, 4);
}

static void test_errors2(void) {
  expect_err("comment-ddash", "<a><!-- a -- b --></a>", XML_E_SYNTAX, 1, 13);
  expect_err("text-cdata-end", "<a>x]]></a>", XML_E_SYNTAX, 1, 7);
  expect_err("unbound-prefix", "<p:a/>", XML_E_UNBOUND_PREFIX, 1, 2);
  expect_err("unbound-attr", "<a p:x='1'/>", XML_E_UNBOUND_PREFIX, 1, 4);
  expect_err("text-prolog", "x<a/>", XML_E_CONTENT, 1, 1);
  expect_err("two-roots", "<a/><b/>", XML_E_CONTENT, 1, 5);
  expect_err("dup-attr", "<a x='1' x='2'/>", XML_E_DUP_ATTR, 1, 10);
  expect_err("lt-in-tag", "<a <b>", XML_E_SYNTAX, 1, 4);
  expect_err("unclosed-cdata", "<a><![CDATA[x", XML_E_UNCLOSED, 1, 4);
}

static void test_positions_multiline(void) {
  rec *r = calloc(1, sizeof *r);
  const char *doc = "<a>\r\n  <b x='1'/>\n</a>";
  run(doc, strlen(doc), 4096, r);
  CHECK(r->final == XML_DONE, "ml: final=%d", r->final);
  for (uint32_t k = 0; k < r->n; k++)
    if (r->evts[k].type == XML_EVT_START_ELEMENT &&
        !strcmp(r->evts[k].name, "b"))
      CHECK(r->evts[k].line == 2 && r->evts[k].col == 3,
            "ml: b at %u:%u", r->evts[k].line, r->evts[k].col);
  for (uint32_t k = 0; k < r->n; k++)
    if (r->evts[k].type == XML_EVT_END_ELEMENT && !strcmp(r->evts[k].name, "a"))
      CHECK(r->evts[k].line == 3 && r->evts[k].col == 1,
            "ml: /a at %u:%u", r->evts[k].line, r->evts[k].col);
  free(r);
  check_chunk_invariant("multiline", doc);
}

static void test_big_tokens(void) {
  /* text run just under the token limit parses fine at any chunking */
  size_t tl = XML_BUF_SIZE - 16;
  char *doc = malloc(tl + 16);
  memcpy(doc, "<a>", 3);
  memset(doc + 3, 'x', tl);
  memcpy(doc + 3 + tl, "</a>", 5);
  rec *r = calloc(1, sizeof *r);
  run(doc, tl + 7, 4096, r);
  CHECK(r->final == XML_DONE && r->n == 3, "big: final=%d n=%u err=%d",
        r->final, r->n, r->err_code);
  free(r);
  free(doc);

  /* beyond the limit: deterministic TOKEN_TOO_LONG for every chunking */
  tl = XML_BUF_SIZE + 4096;
  doc = malloc(tl + 16);
  memcpy(doc, "<a>", 3);
  memset(doc + 3, 'y', tl);
  memcpy(doc + 3 + tl, "</a>", 5);
  rec *ref = calloc(1, sizeof *ref);
  run(doc, tl + 7, tl + 7, ref);
  CHECK(ref->final == XML_ERROR && ref->err_code == XML_E_TOKEN_TOO_LONG,
        "big: err=%d", ref->err_code);
  static const size_t chunks[] = { 1, 7, 4096, 65536 };
  for (size_t c = 0; c < 4; c++) {
    rec *rr = calloc(1, sizeof *rr);
    run(doc, tl + 7, chunks[c], rr);
    CHECK(rr->err_code == ref->err_code && rr->err_line == ref->err_line &&
          rr->err_col == ref->err_col, "big: chunk=%zu err=%d@%u:%u vs %d@%u:%u",
          chunks[c], rr->err_code, rr->err_line, rr->err_col,
          ref->err_code, ref->err_line, ref->err_col);
    free(rr);
  }
  free(ref);
  free(doc);
}

static void test_attr_normalization(void) {
  rec *r = calloc(1, sizeof *r);
  const char *doc = "<a x='p\tq\n\r\nz&#9;w'/>";
  run(doc, strlen(doc), 4096, r);
  CHECK(r->final == XML_DONE, "norm: final=%d err=%d@%u:%u", r->final,
        r->err_code, r->err_line, r->err_col);
  CHECK(!strcmp(r->evts[0].attrs[0].value, "p q  z\tw"),
        "norm: value='%s'", r->evts[0].attrs[0].value);
  free(r);
  check_chunk_invariant("attr-norm", doc);
}

static void test_workset(void) {
  CHECK(sizeof(xml_parser) <= XML_WORKSET_MAX,
        "workset: sizeof(xml_parser)=%zu > %d", sizeof(xml_parser), XML_WORKSET_MAX);
  printf("info: sizeof(xml_parser) = %zu bytes (limit %d)\n",
         sizeof(xml_parser), XML_WORKSET_MAX);
}

static void test_chunk_invariants(void) {
  check_chunk_invariant("simple", "<a>hi</a>");
  check_chunk_invariant("attrs", "<a x=\"1&amp;2\" y='&lt;&#65;'>t&#x42;xt]]&gt;</a>");
  check_chunk_invariant("cdata", "<a><![CDATA[raw <> & ] ]x]]><!-- c- -->done</a>");
  check_chunk_invariant("ns", "<r xmlns=\"urn:d\" xmlns:p=\"urn:p\"><p:c p:a=\"v\" a=\"w\"/></r>");
  check_chunk_invariant("ns-scope", "<a xmlns:p=\"u1\"><b><c p:x=\"1\"/></b><d xmlns:p=\"u2\"><p:e/></d></a>");
  check_chunk_invariant("ns-undecl", "<a xmlns=\"u1\"><b xmlns=\"\"><c/></b></a>");
  check_chunk_invariant("pi-doctype",
    "<?xml version=\"1.0\"?>\n<!DOCTYPE g [ <!ELEMENT g (#PCDATA)> ]>\n<?pi d?>\n<g>Hi</g>\n<!--t-->");
  check_chunk_invariant("mixed-ws", "<a>\r\n  <b/>\n</a>\n");
  check_chunk_invariant("utf8", "<a>\xC3\xA9\xF0\x9F\x98\x80</a>");
  check_chunk_invariant("deep-ish", "<a><b><c><d><e>deep</e></d></c></b></a>");
  check_chunk_invariant("empty-elem", "<a/><b></b><c />");
  check_chunk_invariant("bom", "\xEF\xBB\xBF<a>x</a>");
  check_chunk_invariant("xml-decl-mid", "<a/><?xml version='1.0'?>");
  check_chunk_invariant("doctype-after-root", "<a/><!DOCTYPE x>");
}

static void test_attr_normalization(void);
static void test_more(void);

int main(void) {
  test_workset();
  test_simple();
  test_attrs_entities();
  test_cdata_comment();
  test_namespaces();
  test_ns_scope();
  test_pi_doctype();
  test_deep();
  test_errors();
  test_errors2();
  test_positions_multiline();
  test_big_tokens();
  test_attr_normalization();
  test_more();
  test_chunk_invariants();
  printf("%d checks, %d failures\n", checks, failures);
  return failures ? 1 : 0;
}

static void test_more(void) {
  expect_err("empty-doc", "", XML_E_CONTENT, 1, 1);
  expect_err("ws-only-doc", "  \n ", XML_E_CONTENT, 2, 2);
  expect_err("no-root-misc", "<?pi x?><!--c-->", XML_E_CONTENT, 1, 17);
  expect_err("ns-dup-uri", "<a xmlns:p='u' xmlns:q='u' p:x='1' q:x='2'/>",
             XML_E_DUP_ATTR, 1, 1);
  expect_err("rebind-xml", "<a xmlns:xml='http://x/'/>", XML_E_NS, 1, 4);
}
