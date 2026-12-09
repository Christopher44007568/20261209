#include "xml.h"
#include <string.h>
#include <stdio.h>

enum {
  ST_TEXT, ST_LT, ST_TAG, ST_COMMENT, ST_CDATA, ST_PI, ST_DOCTYPE
};

#define XML_URI "http://www.w3.org/XML/1998/namespace"

static int decode_value(xml_parser *p, uint32_t off, uint32_t *len, int is_attr);

static int is_space(char c) {
  return c == ' ' || c == '\t' || c == '\n' || c == '\r';
}
static int is_name_start(unsigned char c) {
  return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') ||
         c == '_' || c == ':' || c >= 0x80;
}
static int is_name_char(unsigned char c) {
  return is_name_start(c) || (c >= '0' && c <= '9') || c == '-' || c == '.';
}

/* advance line/col over one byte (XML newline rules: \r\n and \r count once) */
static void adv(xml_parser *p, char c) {
  if (c == '\r') { p->scan_line++; p->scan_col = 1; p->cr = 1; }
  else if (c == '\n') {
    if (!p->cr) p->scan_line++;
    p->scan_col = 1; p->cr = 0;
  } else { p->scan_col++; p->cr = 0; }
}

static int set_err_at(xml_parser *p, int code, uint32_t line, uint32_t col,
                      const char *msg) {
  p->failed = 1;
  p->err_code = code;
  p->err_line = line;
  p->err_col = col;
  snprintf(p->err_msg, sizeof p->err_msg, "%s", msg);
  return XML_ERROR;
}

static int set_err(xml_parser *p, int code, const char *msg) {
  return set_err_at(p, code, p->scan_line, p->scan_col, msg);
}

/* position of byte at absolute buffer offset `off` (>= tok), derived by
 * walking from the token start; chunking-independent */
static void pos_of(xml_parser *p, uint32_t off, uint32_t *line, uint32_t *col) {
  uint32_t ln = p->tok_line, cl = p->tok_col;
  int cr = 0;
  for (uint32_t i = p->tok; i < off; i++) {
    char c = p->buf[i];
    if (c == '\r') { ln++; cl = 1; cr = 1; }
    else if (c == '\n') { if (!cr) ln++; cl = 1; cr = 0; }
    else { cl++; cr = 0; }
  }
  *line = ln; *col = cl;
}

static int err_off(xml_parser *p, int code, uint32_t off, const char *msg) {
  uint32_t ln, cl;
  pos_of(p, off, &ln, &cl);
  return set_err_at(p, code, ln, cl, msg);
}

void xml_parser_init(xml_parser *p) {
  memset(p, 0, sizeof *p);
  p->state = ST_TEXT;
  p->tok_line = p->scan_line = 1;
  p->tok_col = p->scan_col = 1;
}

void xml_parser_finish(xml_parser *p) { p->eof = 1; }

size_t xml_parser_feed(xml_parser *p, const char *data, size_t len) {
  if (p->ph == p->pt && p->tok > 0) {
    /* no live events referencing buf: compact consumed prefix */
    memmove(p->buf, p->buf + p->tok, p->end - p->tok);
    p->end -= p->tok;
    p->scan -= p->tok;
    p->tok = 0;
  }
  size_t room = XML_BUF_SIZE - p->end;
  if (len > room) len = room;
  memcpy(p->buf + p->end, data, len);
  p->end += (uint32_t)len;
  return len;
}

const char *xml_err_str(int code) {
  static const char *names[] = {
    "none", "syntax", "entity", "mismatch", "unclosed", "token too long",
    "too deep", "too many attrs", "duplicate attr", "namespace",
    "unbound prefix", "content not allowed", "feed overflow"
  };
  if (code < 0 || code > XML_E_FEED_OVERFLOW) return "unknown";
  return names[code];
}

/* ---- namespace stack ---- */

static const xml_ns_bind *ns_lookup(const xml_parser *p, const char *prefix,
                                    uint32_t plen) {
  for (uint32_t i = p->ns_count; i > 0; i--) {
    const xml_ns_bind *b = &p->ns[i - 1];
    if (b->prefix_len == plen && memcmp(b->prefix, prefix, plen) == 0)
      return b;
  }
  return NULL;
}

static int ns_push(xml_parser *p, const char *prefix, uint32_t plen,
                   const char *uri, uint32_t ulen, uint32_t err_at) {
  if (plen == 3 && memcmp(prefix, "xml", 3) == 0)
    return err_off(p, XML_E_NS, err_at, "cannot rebind 'xml' prefix");
  if (plen == 5 && memcmp(prefix, "xmlns", 5) == 0)
    return err_off(p, XML_E_NS, err_at, "cannot bind 'xmlns' prefix");
  if (ulen == 0 && plen != 0)
    return err_off(p, XML_E_NS, err_at, "cannot undeclare prefixed namespace");
  if (p->ns_count >= XML_NS_MAX)
    return err_off(p, XML_E_NS, err_at, "too many namespace bindings");
  if (ulen > XML_NS_URI_MAX)
    return err_off(p, XML_E_NS, err_at, "namespace URI too long");
  xml_ns_bind *b = &p->ns[p->ns_count++];
  b->prefix_len = (uint16_t)plen;
  b->uri_len = (uint16_t)ulen;
  memcpy(b->prefix, prefix, plen);
  memcpy(b->uri, uri, ulen);
  return 0;
}

/* ---- pending event queue ---- */

static xml_event *pend_new(xml_parser *p, xml_event_type t) {
  xml_event *e = &p->pend[p->pt];
  memset(e, 0, sizeof *e);
  e->type = t;
  e->line = p->tok_line;
  e->col = p->tok_col;
  p->pt++;
  return e;
}

/* ---- entity decoding (in place, decoded <= encoded) ---- */

static int utf8_encode(char *out, uint32_t cp) {
  if (cp < 0x80) { out[0] = (char)cp; return 1; }
  if (cp < 0x800) {
    out[0] = (char)(0xC0 | (cp >> 6));
    out[1] = (char)(0x80 | (cp & 0x3F));
    return 2;
  }
  if (cp < 0x10000) {
    out[0] = (char)(0xE0 | (cp >> 12));
    out[1] = (char)(0x80 | ((cp >> 6) & 0x3F));
    out[2] = (char)(0x80 | (cp & 0x3F));
    return 3;
  }
  out[0] = (char)(0xF0 | (cp >> 18));
  out[1] = (char)(0x80 | ((cp >> 12) & 0x3F));
  out[2] = (char)(0x80 | ((cp >> 6) & 0x3F));
  out[3] = (char)(0x80 | (cp & 0x3F));
  return 4;
}

/* Decode entities in buf[off .. off+*len) in place. */
static int decode_entities(xml_parser *p, uint32_t off, uint32_t *len) {
  char *b = p->buf;
  uint32_t n = *len, w = 0;
  for (uint32_t r = 0; r < n;) {
    char c = b[off + r];
    if (c != '&') { b[off + w++] = c; r++; continue; }
    uint32_t ref = r;
    r++;
    uint32_t cp;
    if (r < n && b[off + r] == '#') {
      r++;
      int hex = 0;
      if (r < n && (b[off + r] == 'x' || b[off + r] == 'X')) { hex = 1; r++; }
      uint32_t start = r;
      cp = 0;
      while (r < n) {
        unsigned char d = (unsigned char)b[off + r];
        int v = -1;
        if (d >= '0' && d <= '9') v = d - '0';
        else if (hex && d >= 'a' && d <= 'f') v = d - 'a' + 10;
        else if (hex && d >= 'A' && d <= 'F') v = d - 'A' + 10;
        if (v < 0) break;
        cp = cp * (hex ? 16 : 10) + (uint32_t)v;
        if (cp > 0x10FFFF) cp = 0x110000; /* clamp, rejected below */
        r++;
      }
      if (r == start || r >= n || b[off + r] != ';') {
        return err_off(p, XML_E_ENTITY, off + ref, "bad character reference");
      }
      r++;
      if (cp == 0 || cp > 0x10FFFF || (cp >= 0xD800 && cp <= 0xDFFF)) {
        return err_off(p, XML_E_ENTITY, off + ref, "invalid code point");
      }
    } else {
      uint32_t start = r;
      while (r < n && b[off + r] != ';') {
        if (!is_name_char((unsigned char)b[off + r])) break;
        r++;
      }
      if (r >= n || b[off + r] != ';' || r == start) {
        return err_off(p, XML_E_ENTITY, off + ref, "unterminated entity reference");
      }
      uint32_t nl = r - start;
      const char *nm = b + off + start;
      r++;
      if (nl == 2 && memcmp(nm, "lt", 2) == 0) cp = '<';
      else if (nl == 2 && memcmp(nm, "gt", 2) == 0) cp = '>';
      else if (nl == 3 && memcmp(nm, "amp", 3) == 0) cp = '&';
      else if (nl == 4 && memcmp(nm, "quot", 4) == 0) cp = '"';
      else if (nl == 4 && memcmp(nm, "apos", 4) == 0) cp = '\'';
      else {
        return err_off(p, XML_E_ENTITY, off + ref, "unknown entity");
      }
    }
    w += (uint32_t)utf8_encode(b + off + w, cp);
  }
  *len = w;
  return 0;
}

/* ---- token emitters (token fully in buf: [tok, scan) ) ---- */

/* parse a qualified name at buf[i..end); splits prefix:local */
static int parse_qname(xml_parser *p, uint32_t *io, uint32_t end,
                       uint32_t *pre_off, uint32_t *pre_len,
                       uint32_t *loc_off, uint32_t *loc_len) {
  uint32_t i = *io;
  if (i >= end || !is_name_start((unsigned char)p->buf[i]))
    return err_off(p, XML_E_SYNTAX, i, "expected name");
  uint32_t start = i;
  int colons = 0;
  uint32_t colon_at = 0;
  while (i < end && is_name_char((unsigned char)p->buf[i])) {
    if (p->buf[i] == ':') { colons++; colon_at = i; }
    i++;
  }
  if (colons > 1)
    return err_off(p, XML_E_SYNTAX, colon_at, "multiple ':' in name");
  if (colons == 1) {
    if (colon_at == start || colon_at + 1 == i)
      return err_off(p, XML_E_SYNTAX, colon_at, "bad ':' in name");
    *pre_off = start; *pre_len = colon_at - start;
    *loc_off = colon_at + 1; *loc_len = i - colon_at - 1;
  } else {
    *pre_off = 0; *pre_len = 0;
    *loc_off = start; *loc_len = i - start;
  }
  *io = i;
  return 0;
}

static void skip_spaces(xml_parser *p, uint32_t *io, uint32_t end) {
  while (*io < end && is_space(p->buf[*io])) (*io)++;
}

/* resolve prefix to URI; NULL prefix w/ use_default handles default ns */
static int resolve(xml_parser *p, uint32_t pre_off, uint32_t pre_len,
                   int use_default, const char **uri, uint32_t *ulen,
                   uint32_t err_at) {
  *uri = NULL; *ulen = 0;
  if (pre_len == 0) {
    if (use_default) {
      const xml_ns_bind *b = ns_lookup(p, "", 0);
      if (b && b->uri_len) { *uri = b->uri; *ulen = b->uri_len; }
    }
    return 0;
  }
  if (pre_len == 3 && memcmp(p->buf + pre_off, "xml", 3) == 0) {
    *uri = XML_URI; *ulen = (uint32_t)sizeof(XML_URI) - 1;
    return 0;
  }
  if (pre_len == 5 && memcmp(p->buf + pre_off, "xmlns", 5) == 0)
    return err_off(p, XML_E_NS, err_at, "'xmlns' not allowed as prefix");
  const xml_ns_bind *b = ns_lookup(p, p->buf + pre_off, pre_len);
  if (!b)
    return err_off(p, XML_E_UNBOUND_PREFIX, err_at, "unbound prefix");
  *uri = b->uri; *ulen = b->uri_len;
  return 0;
}

static int emit_text(xml_parser *p, uint32_t tend) {
  uint32_t len = tend - p->tok;
  if (len == 0) return 1; /* no event, keep scanning */
  if (decode_value(p, p->tok, &len, 0) != 0)
    return XML_ERROR;
  if (p->depth == 0) {
    for (uint32_t i = 0; i < len; i++)
      if (!is_space(p->buf[p->tok + i]))
        return err_off(p, XML_E_CONTENT, p->tok + i,
                       "character data outside root element");
  }
  xml_event *e = pend_new(p, XML_EVT_TEXT);
  e->data = p->buf + p->tok;
  e->data_len = len;
  p->seen_any = 1;
  return 1;
}

/* normalize line endings in place (\r\n, \r -> \n); attrs: also \t,\n -> ' ' */
static uint32_t normalize(char *b, uint32_t n, int is_attr) {
  uint32_t w = 0;
  for (uint32_t r = 0; r < n; r++) {
    char c = b[r];
    if (c == '\r') {
      if (r + 1 < n && b[r + 1] == '\n') r++;
      b[w++] = is_attr ? ' ' : '\n';
    } else if (is_attr && (c == '\t' || c == '\n')) {
      b[w++] = ' ';
    } else {
      b[w++] = c;
    }
  }
  return w;
}

/* decode entities + normalize for text (is_attr=0) or attr value */
static int decode_value(xml_parser *p, uint32_t off, uint32_t *len,
                        int is_attr) {
  *len = normalize(p->buf + off, *len, is_attr);
  return decode_entities(p, off, len);
}

static int emit_start_tag(xml_parser *p) {
  char *b = p->buf;
  uint32_t i = p->tok + 1, tend = p->scan - 1; /* scan-1 at '>' */
  int selfclose = 0;
  uint32_t cend = tend;
  while (cend > i && is_space(b[cend - 1])) cend--;
  if (cend > i && b[cend - 1] == '/') { selfclose = 1; cend--; }

  uint32_t epre_off, epre_len, eloc_off, eloc_len;
  if (parse_qname(p, &i, cend, &epre_off, &epre_len, &eloc_off, &eloc_len))
    return XML_ERROR;
  uint32_t qname_off = epre_len ? epre_off : eloc_off;
  uint32_t qname_len = epre_len ? (eloc_off + eloc_len - epre_off) : eloc_len;

  /* raw attribute offsets */
  uint32_t noff[XML_MAX_ATTRS], nlen[XML_MAX_ATTRS];
  uint32_t voff[XML_MAX_ATTRS], vlen[XML_MAX_ATTRS];
  uint32_t na = 0;
  int need_space = 0;
  for (;;) {
    uint32_t before = i;
    skip_spaces(p, &i, cend);
    if (i >= cend) break;
    if (need_space && i == before)
      return err_off(p, XML_E_SYNTAX, i, "missing space between attributes");
    need_space = 1;
    if (na >= XML_MAX_ATTRS)
      return err_off(p, XML_E_TOO_MANY_ATTRS, i, "too many attributes");
    uint32_t ns = i;
    if (!is_name_start((unsigned char)b[i]))
      return err_off(p, XML_E_SYNTAX, i, "expected attribute name");
    while (i < cend && is_name_char((unsigned char)b[i])) i++;
    noff[na] = ns; nlen[na] = i - ns;
    skip_spaces(p, &i, cend);
    if (i >= cend || b[i] != '=')
      return err_off(p, XML_E_SYNTAX, i, "expected '=' after attribute name");
    i++;
    skip_spaces(p, &i, cend);
    if (i >= cend || (b[i] != '"' && b[i] != '\''))
      return err_off(p, XML_E_SYNTAX, i, "expected quoted attribute value");
    char q = b[i++];
    uint32_t vs = i;
    while (i < cend && b[i] != q) {
      if (b[i] == '<')
        return err_off(p, XML_E_SYNTAX, i, "'<' in attribute value");
      i++;
    }
    if (i >= cend)
      return err_off(p, XML_E_SYNTAX, i, "unterminated attribute value");
    voff[na] = vs; vlen[na] = i - vs;
    i++;
    na++;
  }
  /* decode values right-to-left (in-place decode shifts later bytes) */
  for (uint32_t k = na; k > 0; k--) {
    if (decode_value(p, voff[k - 1], &vlen[k - 1], 1))
      return XML_ERROR;
  }
  /* duplicate qname check */
  for (uint32_t x = 0; x < na; x++)
    for (uint32_t y = x + 1; y < na; y++)
      if (nlen[x] == nlen[y] &&
          memcmp(b + noff[x], b + noff[y], nlen[x]) == 0)
        return err_off(p, XML_E_DUP_ATTR, noff[y], "duplicate attribute");

  if (p->depth == 0) {
    if (p->seen_root)
      return err_off(p, XML_E_CONTENT, p->tok, "multiple root elements");
    p->seen_root = 1;
  }

  /* namespace declarations first */
  uint32_t ns_added = 0;
  for (uint32_t k = 0; k < na; k++) {
    const char *nm = b + noff[k];
    uint32_t nl = nlen[k];
    int is_def = (nl == 5 && memcmp(nm, "xmlns", 5) == 0);
    int is_pfx = (nl > 6 && memcmp(nm, "xmlns:", 6) == 0);
    if (!is_def && !is_pfx) continue;
    const char *pfx = is_def ? "" : nm + 6;
    uint32_t pl = is_def ? 0 : nl - 6;
    if (ns_push(p, pfx, pl, b + voff[k], vlen[k], noff[k]))
      return XML_ERROR;
    ns_added++;
    xml_event *e = pend_new(p, XML_EVT_START_NS);
    const xml_ns_bind *bind = &p->ns[p->ns_count - 1];
    e->prefix = bind->prefix; e->prefix_len = bind->prefix_len;
    e->ns_uri = bind->uri;    e->ns_uri_len = bind->uri_len;
  }

  /* resolve element name */
  const char *uri = NULL;
  uint32_t ulen = 0;
  if (resolve(p, epre_off, epre_len, epre_len ? 0 : 1, &uri, &ulen, p->tok + 1))
    return XML_ERROR;

  /* materialize attributes (skip xmlns decls) */
  p->attr_count = 0;
  for (uint32_t k = 0; k < na; k++) {
    const char *nm = b + noff[k];
    uint32_t nl = nlen[k];
    if ((nl == 5 && memcmp(nm, "xmlns", 5) == 0) ||
        (nl > 6 && memcmp(nm, "xmlns:", 6) == 0))
      continue;
    xml_attr *a = &p->attrs[p->attr_count++];
    /* split prefix */
    const char *colon = memchr(nm, ':', nl);
    if (colon) {
      a->prefix = nm; a->prefix_len = (uint32_t)(colon - nm);
      a->name = colon + 1; a->name_len = nl - a->prefix_len - 1;
      uint32_t poff = noff[k];
      if (resolve(p, poff, a->prefix_len, 0, &a->ns_uri, &a->ns_uri_len, poff))
        return XML_ERROR;
    } else {
      a->prefix = NULL; a->prefix_len = 0;
      a->name = nm; a->name_len = nl;
      a->ns_uri = NULL; a->ns_uri_len = 0;
    }
    a->value = b + voff[k]; a->value_len = vlen[k];
  }
  /* namespace-well-formedness: no two attrs with same (uri, local name) */
  for (uint32_t x = 0; x < p->attr_count; x++)
    for (uint32_t y = x + 1; y < p->attr_count; y++) {
      xml_attr *A = &p->attrs[x], *B = &p->attrs[y];
      if (A->name_len == B->name_len && A->ns_uri_len == B->ns_uri_len &&
          memcmp(A->name, B->name, A->name_len) == 0 &&
          (A->ns_uri_len == 0 ||
           memcmp(A->ns_uri, B->ns_uri, A->ns_uri_len) == 0))
        return err_off(p, XML_E_DUP_ATTR, p->tok, "duplicate attribute");
    }

  xml_event *e = pend_new(p, XML_EVT_START_ELEMENT);
  e->name = b + eloc_off;   e->name_len = eloc_len;
  e->prefix = epre_len ? b + epre_off : NULL; e->prefix_len = epre_len;
  e->ns_uri = uri; e->ns_uri_len = ulen;
  e->attrs = p->attrs; e->attr_count = p->attr_count;

  if (selfclose) {
    xml_event *ce = pend_new(p, XML_EVT_END_ELEMENT);
    *ce = *e;
    ce->type = XML_EVT_END_ELEMENT;
    ce->attrs = NULL; ce->attr_count = 0;
    for (uint32_t k = 0; k < ns_added; k++) {
      xml_event *ne = pend_new(p, XML_EVT_END_NS);
      const xml_ns_bind *bind = &p->ns[p->ns_count - ns_added + k];
      ne->prefix = bind->prefix; ne->prefix_len = bind->prefix_len;
    }
    p->ns_pop = ns_added;
  } else {
    if (p->depth >= XML_MAX_DEPTH)
      return err_off(p, XML_E_TOO_DEEP, p->tok, "nesting too deep");
    if (qname_len > XML_NAME_ARENA - p->arena_used)
      return err_off(p, XML_E_TOO_DEEP, p->tok, "element name arena full");
    memcpy(p->name_arena + p->arena_used, b + qname_off, qname_len);
    xml_elem_frame *f = &p->elems[p->depth++];
    f->name_off = p->arena_used;
    f->name_len = qname_len;
    f->ns_added = ns_added;
    p->arena_used += qname_len;
  }
  p->seen_any = 1;
  return 1;
}

static int emit_end_tag(xml_parser *p) {
  char *b = p->buf;
  uint32_t i = p->tok + 2, cend = p->scan - 1; /* scan-1 at '>' */
  uint32_t pre_off, pre_len, loc_off, loc_len;
  if (parse_qname(p, &i, cend, &pre_off, &pre_len, &loc_off, &loc_len))
    return XML_ERROR;
  skip_spaces(p, &i, cend);
  if (i != cend)
    return err_off(p, XML_E_SYNTAX, i, "junk in end tag");
  uint32_t qoff = pre_len ? pre_off : loc_off;
  uint32_t qlen = pre_len ? (loc_off + loc_len - pre_off) : loc_len;
  if (p->depth == 0)
    return err_off(p, XML_E_MISMATCH, p->tok, "end tag without start tag");
  xml_elem_frame *f = &p->elems[p->depth - 1];
  if (qlen != f->name_len ||
      memcmp(p->name_arena + f->name_off, b + qoff, qlen) != 0)
    return err_off(p, XML_E_MISMATCH, p->tok, "end tag does not match");

  const char *uri = NULL;
  uint32_t ulen = 0;
  if (resolve(p, pre_off, pre_len, pre_len ? 0 : 1, &uri, &ulen, p->tok + 2))
    return XML_ERROR;

  xml_event *e = pend_new(p, XML_EVT_END_ELEMENT);
  e->name = b + loc_off;   e->name_len = loc_len;
  e->prefix = pre_len ? b + pre_off : NULL; e->prefix_len = pre_len;
  e->ns_uri = uri; e->ns_uri_len = ulen;
  for (uint32_t k = 0; k < f->ns_added; k++) {
    xml_event *ne = pend_new(p, XML_EVT_END_NS);
    const xml_ns_bind *bind = &p->ns[p->ns_count - f->ns_added + k];
    ne->prefix = bind->prefix; ne->prefix_len = bind->prefix_len;
  }
  p->ns_pop = f->ns_added;
  p->depth--;
  p->arena_used -= f->name_len;
  p->seen_any = 1;
  return 1;
}

static int emit_simple(xml_parser *p, xml_event_type t, uint32_t coff,
                       uint32_t cend) {
  xml_event *e = pend_new(p, t);
  uint32_t len = cend - coff;
  if (t == XML_EVT_CDATA || t == XML_EVT_COMMENT)
    len = normalize(p->buf + coff, len, 0);
  e->data = p->buf + coff;
  e->data_len = len;
  p->seen_any = 1;
  return 1;
}

static int emit_pi(xml_parser *p, uint32_t cend) {
  char *b = p->buf;
  uint32_t i = p->tok + 2;
  if (i >= cend || !is_name_start((unsigned char)b[i]))
    return err_off(p, XML_E_SYNTAX, i, "expected PI target");
  uint32_t tstart = i;
  while (i < cend && is_name_char((unsigned char)b[i])) i++;
  uint32_t tlen = i - tstart;
  int is_xml = 0;
  if (tlen == 3) {
    char t0 = b[tstart], t1 = b[tstart + 1], t2 = b[tstart + 2];
    is_xml = (t0 == 'x' || t0 == 'X') && (t1 == 'm' || t1 == 'M') &&
             (t2 == 'l' || t2 == 'L');
  }
  if (is_xml && p->seen_any)
    return err_off(p, XML_E_SYNTAX, p->tok,
                   "XML declaration only allowed at document start");
  if (i < cend && !is_space(b[i]))
    return err_off(p, XML_E_SYNTAX, i, "expected space after PI target");
  skip_spaces(p, &i, cend);
  xml_event *e = pend_new(p, XML_EVT_PI);
  e->name = b + tstart; e->name_len = tlen;
  e->data = b + i;      e->data_len = cend - i;
  p->seen_any = 1;
  return 1;
}


/* ---- fast-skip tables: 0 = byte cannot be interesting in that state ---- */
static uint8_t sk_tab[8][256];
static int sk_ready;

static void sk_init(void) {
  for (int s = 0; s < 8; s++) {
    memset(sk_tab[s], 0, sizeof sk_tab[s]);
    for (int c = 0; c < 0x20; c++)
      if (c != '\t') sk_tab[s][c] = 1;      /* \n, \r, invalid controls */
    sk_tab[s]['\n'] = sk_tab[s]['\r'] = 1;
  }
  const char *sp[8];
  sp[ST_TEXT] = "<]>";
  sp[ST_LT] = "";
  sp[ST_TAG] = "\"'<>";
  sp[ST_COMMENT] = "->";
  sp[ST_CDATA] = "]>";
  sp[ST_PI] = "?>";
  sp[ST_DOCTYPE] = "\"'[]>";
  for (int s = 0; s < 8; s++) {
    if (s == ST_LT) { memset(sk_tab[s], 1, 256); continue; }
    for (const char *c = sp[s]; c && *c; c++) sk_tab[s][(unsigned char)*c] = 1;
  }
  sk_ready = 1;
}

/* ---- main scan loop ---- */

static int token_done(xml_parser *p, uint32_t content_end) {
  /* returns emit result; consumes token and resets to ST_TEXT */
  int r;
  uint8_t st = p->state;
  if (st == ST_TAG)
    r = p->tag_is_end ? emit_end_tag(p) : emit_start_tag(p);
  else if (st == ST_COMMENT)
    r = emit_simple(p, XML_EVT_COMMENT, p->tok + 4, content_end);
  else if (st == ST_CDATA)
    r = emit_simple(p, XML_EVT_CDATA, p->tok + 9, content_end);
  else if (st == ST_PI)
    r = emit_pi(p, content_end);
  else /* ST_DOCTYPE */
    r = 1; /* no event */
  if (r == XML_ERROR) return r;
  if (st == ST_DOCTYPE && p->seen_root)
    return err_off(p, XML_E_CONTENT, p->tok, "DOCTYPE after root element");
  if (st == ST_DOCTYPE) p->seen_any = 1;
  p->state = ST_TEXT;
  p->run = p->sub = p->quote = 0;
  p->tok = p->scan;
  p->tok_line = p->scan_line;
  p->tok_col = p->scan_col;
  return r;
}

static int dequeue(xml_parser *p, xml_event *evt) {
  *evt = p->pend[p->ph++];
  if (p->ph == p->pt) {
    p->ph = p->pt = 0;
    if (p->ns_pop) { p->ns_count -= p->ns_pop; p->ns_pop = 0; }
  }
  return XML_HAVE_EVENT;
}

int xml_parser_next(xml_parser *p, xml_event *evt) {
  if (p->ph != p->pt) return dequeue(p, evt);
  if (p->failed) return XML_ERROR;

  /* UTF-8 BOM at absolute start */
  if (!p->bom) {
    if (p->end < 3 && !p->eof) return XML_NEED_DATA;
    p->bom = 1;
    if (p->end >= 3 && (unsigned char)p->buf[0] == 0xEF &&
        (unsigned char)p->buf[1] == 0xBB && (unsigned char)p->buf[2] == 0xBF) {
      for (int k = 0; k < 3; k++) adv(p, p->buf[p->scan++]);
      p->tok = p->scan;
      p->tok_line = p->scan_line; p->tok_col = p->scan_col;
    }
  }

  if (!sk_ready) sk_init();
  for (;;) {
    while (p->scan < p->end) {
      if (p->run == 0) {
        const uint8_t *sk = sk_tab[p->state];
        uint32_t skipped = 0;
        while (p->scan < p->end && !sk[(unsigned char)p->buf[p->scan]]) {
          p->scan++;
          skipped++;
        }
        if (skipped) { p->scan_col += skipped; p->cr = 0; }
        if (p->scan >= p->end) break;
      }
      char c = p->buf[p->scan];
      uint32_t i = p->scan;
      switch (p->state) {
      case ST_TEXT:
        if (c == '<') {
          int r = 1;
          if (p->tok < i) r = emit_text(p, i);
          if (r == XML_ERROR) return r;
          p->state = ST_LT; p->sub = 0; p->lt_pat = 0;
          p->tok = i; p->tok_line = p->scan_line; p->tok_col = p->scan_col;
          adv(p, c); p->scan++;
          if (p->pt > 0) return dequeue(p, evt);
          break;
        }
        if ((unsigned char)c < 0x20 && c != '\t' && c != '\n' && c != '\r')
          return err_off(p, XML_E_SYNTAX, i, "invalid control character");
        if (c == ']') p->run = p->run < 2 ? p->run + 1 : 2;
        else if (c == '>' && p->run == 2)
          return err_off(p, XML_E_SYNTAX, i, "']]>' not allowed in content");
        else p->run = 0;
        adv(p, c); p->scan++;
        break;

      case ST_LT:
        if (p->sub == 0) {
          if (c == '/') { p->tag_is_end = 1; p->state = ST_TAG; p->quote = 0; }
          else if (c == '?') { p->state = ST_PI; p->run = 0; }
          else if (c == '!') p->sub = 1;
          else if (is_name_start((unsigned char)c)) {
            p->tag_is_end = 0; p->state = ST_TAG; p->quote = 0;
          } else return err_off(p, XML_E_SYNTAX, i, "invalid markup");
        } else if (p->sub == 1) {
          if (c == '-') { p->lt_pat = 1; p->sub = 2; }
          else if (c == '[') { p->lt_pat = 2; p->sub = 2; }
          else if (c == 'D') { p->lt_pat = 3; p->sub = 2; }
          else return err_off(p, XML_E_SYNTAX, i, "invalid markup");
        } else {
          static const char *pat[4] = { "", "-", "CDATA[", "OCTYPE" };
          uint32_t k = p->sub - 2;
          char want = pat[p->lt_pat][k];
          if (c != want)
            return err_off(p, XML_E_SYNTAX, i, "invalid markup");
          p->sub++;
          if (pat[p->lt_pat][k + 1] == '\0') {
            if (p->lt_pat == 1) { p->state = ST_COMMENT; p->run = 0; }
            else if (p->lt_pat == 2) { p->state = ST_CDATA; p->run = 0; }
            else { p->state = ST_DOCTYPE; p->dt_depth = 0; p->quote = 0; }
          }
        }
        adv(p, c); p->scan++;
        break;

      case ST_TAG:
        if (p->quote) {
          if (c == p->quote) p->quote = 0;
        } else if (c == '"' || c == '\'') p->quote = c;
        else if (c == '<')
          return err_off(p, XML_E_SYNTAX, i, "'<' inside tag");
        else if (c == '>') {
          adv(p, c); p->scan++;
          int r = token_done(p, 0);
          if (r == XML_ERROR) return r;
          return dequeue(p, evt);
        }
        adv(p, c); p->scan++;
        break;

      case ST_COMMENT:
        if (p->run == 2) {
          if (c != '>')
            return err_off(p, XML_E_SYNTAX, i, "'--' inside comment");
          adv(p, c); p->scan++;
          int r = token_done(p, i - 2);
          if (r == XML_ERROR) return r;
          return dequeue(p, evt);
        }
        if (c == '-') p->run++;
        else p->run = 0;
        adv(p, c); p->scan++;
        break;

      case ST_CDATA:
        if (c == ']') p->run = p->run < 2 ? p->run + 1 : 2;
        else if (c == '>' && p->run == 2) {
          adv(p, c); p->scan++;
          int r = token_done(p, i - 2);
          if (r == XML_ERROR) return r;
          return dequeue(p, evt);
        } else p->run = 0;
        adv(p, c); p->scan++;
        break;

      case ST_PI:
        if (c == '?') p->run = 1;
        else if (c == '>' && p->run == 1) {
          adv(p, c); p->scan++;
          int r = token_done(p, i - 1);
          if (r == XML_ERROR) return r;
          return dequeue(p, evt);
        } else p->run = 0;
        adv(p, c); p->scan++;
        break;

      case ST_DOCTYPE:
        if (p->quote) {
          if (c == p->quote) p->quote = 0;
        } else if (c == '"' || c == '\'') p->quote = c;
        else if (c == '[') p->dt_depth++;
        else if (c == ']') { if (p->dt_depth) p->dt_depth--; }
        else if (c == '>' && p->dt_depth == 0) {
          adv(p, c); p->scan++;
          int r = token_done(p, 0);
          if (r == XML_ERROR) return r;
          if (p->pt > 0) return dequeue(p, evt);
          break;
        }
        adv(p, c); p->scan++;
        break;
      }
    }

    /* need more input, or finalize at EOF */
    if (!p->eof) {
      if (p->end == XML_BUF_SIZE && p->tok == 0)
        return set_err_at(p, XML_E_TOKEN_TOO_LONG, p->tok_line, p->tok_col,
                          "single token exceeds XML_BUF_SIZE");
      return XML_NEED_DATA;
    }
    if (p->state != ST_TEXT)
      return set_err_at(p, XML_E_UNCLOSED, p->tok_line, p->tok_col,
                        "unclosed markup at end of input");
    if (p->tok < p->end) {
      int r = emit_text(p, p->end);
      if (r == XML_ERROR) return r;
      p->tok = p->end;
      p->tok_line = p->scan_line; p->tok_col = p->scan_col;
      return dequeue(p, evt);
    }
    if (p->depth > 0)
      return set_err(p, XML_E_UNCLOSED, "unclosed element at end of input");
    if (!p->seen_root)
      return set_err(p, XML_E_CONTENT, "document has no root element");
    return XML_DONE;
  }
}
