/* xml.h - Streaming XML event parser.
 *
 * Properties:
 *  - Events for elements, attributes, text, CDATA, comments, PIs and
 *    namespace bindings, identical for any input chunking.
 *  - Error positions (line/col) are chunking-independent.
 *  - Fixed working set: sizeof(xml_parser) <= XML_WORKSET_MAX (256 KB),
 *    no dynamic allocation. Single tokens are limited to XML_BUF_SIZE.
 *  - O(n) scanning; throughput is independent of feed chunk size.
 */
#ifndef XML_H
#define XML_H

#include <stdint.h>
#include <stddef.h>

#define XML_BUF_SIZE     (64 * 1024)  /* max single token (tag/text/cdata/...) */
#define XML_MAX_DEPTH    128          /* max element nesting */
#define XML_MAX_ATTRS    32           /* max attributes per element */
#define XML_NAME_ARENA   (16 * 1024)  /* stack of open element names */
#define XML_NS_MAX       128          /* max live namespace bindings */
#define XML_NS_PREFIX_MAX 64
#define XML_NS_URI_MAX   256
#define XML_PEND_MAX     (2 * XML_MAX_ATTRS + 4)
#define XML_WORKSET_MAX  (256 * 1024)

typedef enum {
  XML_EVT_NONE = 0,
  XML_EVT_START_ELEMENT,   /* name/prefix/ns_uri + attrs set */
  XML_EVT_END_ELEMENT,     /* name/prefix/ns_uri set */
  XML_EVT_TEXT,            /* data set (entities decoded) */
  XML_EVT_CDATA,           /* data set */
  XML_EVT_COMMENT,         /* data set */
  XML_EVT_PI,              /* name = target, data = content */
  XML_EVT_START_NS,        /* prefix + ns_uri set */
  XML_EVT_END_NS           /* prefix set */
} xml_event_type;

typedef struct {
  const char *name;   uint32_t name_len;    /* local name */
  const char *prefix; uint32_t prefix_len;  /* NULL if none */
  const char *ns_uri; uint32_t ns_uri_len;  /* resolved URI, NULL if none */
  const char *value;  uint32_t value_len;   /* entities decoded */
} xml_attr;

typedef struct {
  xml_event_type type;
  uint32_t line, col;              /* 1-based position of event start */
  const char *name;   uint32_t name_len;
  const char *prefix; uint32_t prefix_len;
  const char *ns_uri; uint32_t ns_uri_len;
  const char *data;   uint32_t data_len;
  const xml_attr *attrs; uint32_t attr_count;  /* START_ELEMENT only */
} xml_event;

/* xml_parser_next() return codes */
#define XML_NEED_DATA 0
#define XML_HAVE_EVENT 1
#define XML_DONE 2
#define XML_ERROR (-1)

/* error codes (parser.err_code) */
typedef enum {
  XML_E_NONE = 0,
  XML_E_SYNTAX,          /* malformed markup */
  XML_E_ENTITY,          /* bad/unknown entity reference */
  XML_E_MISMATCH,        /* end tag does not match open element */
  XML_E_UNCLOSED,        /* EOF inside token or with open elements */
  XML_E_TOKEN_TOO_LONG,  /* single token exceeds XML_BUF_SIZE */
  XML_E_TOO_DEEP,        /* nesting exceeds XML_MAX_DEPTH */
  XML_E_TOO_MANY_ATTRS,
  XML_E_DUP_ATTR,
  XML_E_NS,              /* namespace binding error */
  XML_E_UNBOUND_PREFIX,
  XML_E_CONTENT,         /* content not allowed here (prolog/epilog) */
  XML_E_FEED_OVERFLOW    /* feed() contract violated / buffer full */
} xml_err_code;

typedef struct {
  uint32_t name_off, name_len, ns_added;
} xml_elem_frame;

typedef struct {
  uint16_t prefix_len, uri_len;
  char prefix[XML_NS_PREFIX_MAX];
  char uri[XML_NS_URI_MAX];
} xml_ns_bind;

typedef struct xml_parser {
  char buf[XML_BUF_SIZE];
  uint32_t end;        /* valid bytes in buf */
  uint32_t scan;       /* scan cursor */
  uint32_t tok;        /* start of current token */
  uint32_t tok_line, tok_col;
  uint32_t scan_line, scan_col;
  uint8_t state, lt_pat, quote, cr, run, sub, tag_is_end, bom;
  uint8_t eof, failed, seen_root, seen_any;
  uint32_t dt_depth;

  xml_elem_frame elems[XML_MAX_DEPTH];
  char name_arena[XML_NAME_ARENA];
  uint32_t arena_used, depth;

  xml_ns_bind ns[XML_NS_MAX];
  uint32_t ns_count, ns_pop;

  xml_attr attrs[XML_MAX_ATTRS];
  uint32_t attr_count;

  xml_event pend[XML_PEND_MAX];
  uint32_t ph, pt;

  int err_code;
  uint32_t err_line, err_col;
  char err_msg[96];
} xml_parser;

void xml_parser_init(xml_parser *p);

/* Append input. Intended when xml_parser_next() returned XML_NEED_DATA.
 * Returns the number of bytes accepted (<= len); re-feed the rest after
 * draining events with xml_parser_next(). Never fails. */
size_t xml_parser_feed(xml_parser *p, const char *data, size_t len);

/* Signal end of input. Afterwards xml_parser_next() yields remaining
 * events, then XML_DONE, or XML_ERROR for unclosed constructs. */
void xml_parser_finish(xml_parser *p);

/* Pull the next event. Event pointers stay valid until the next
 * xml_parser_next()/xml_parser_feed() call. */
int xml_parser_next(xml_parser *p, xml_event *evt);

const char *xml_err_str(int err_code);

#endif
