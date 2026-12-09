"""Inline CommonMark tokenizer and canonical-node builder."""

from __future__ import annotations

from dataclasses import dataclass
import html
import re
from typing import Any

from .model import Node


_ESCAPABLE = frozenset(r"""!"#$%&'()*+,-./:;<=>?@[\]^_`{|}~""")
_ENTITY_RE = re.compile(r"&(?:#[xX][0-9a-fA-F]+|#[0-9]+|[A-Za-z][A-Za-z0-9]*);")
_AUTOLINK_RE = re.compile(r"<([A-Za-z][A-Za-z0-9+.-]{1,31}:[^\s<>]*)>")
_EMAIL_RE = re.compile(
    r"<([A-Za-z0-9.!#$%&'*+/=?^_`{|}~-]+@"
    r"[A-Za-z0-9](?:[A-Za-z0-9-]*[A-Za-z0-9])?"
    r"(?:\.[A-Za-z0-9](?:[A-Za-z0-9-]*[A-Za-z0-9])?)*)>"
)
_HTML_RE = re.compile(
    r"<(?:/?[A-Za-z][A-Za-z0-9-]*"
    r"(?:\s+[A-Za-z_:][A-Za-z0-9_.:-]*(?:=[^ \t\n\"'=<>`]+)?)*"
    r"\s*/?|!--(?:[^-]|-[^-])*-->|!\[CDATA\[[\s\S]*?\]\]|"
    r"\?[^\n]*?\?)>"
)


@dataclass(slots=True)
class Options:
    max_depth: int = 128


@dataclass(slots=True)
class _Delimiter:
    marker: str
    length: int
    token: int
    can_open: bool
    can_close: bool
    end: int = -1


@dataclass(slots=True)
class _Tok:
    type: str
    content: str = ""
    attrs: dict[str, Any] | None = None
    nesting: int = 0
    delimiter: bool = False


def normalize_label(label: str) -> str:
    return " ".join(label.split()).casefold()


def _scan_delims(src: str, start: int, marker: str) -> tuple[int, bool, bool]:
    end = start
    while end < len(src) and src[end] == marker:
        end += 1
    before = src[start - 1] if start else " "
    after = src[end] if end < len(src) else " "
    left = after.isspace() is False and (
        not _is_punct(after) or before.isspace() or _is_punct(before)
    )
    right = before.isspace() is False and (
        not _is_punct(before) or after.isspace() or _is_punct(after)
    )
    if marker == "_":
        can_open = left and (not right or _is_punct(before))
        can_close = right and (not left or _is_punct(after))
    else:
        can_open = left
        can_close = right
    return end - start, can_open, can_close


def _is_punct(ch: str) -> bool:
    return ch in _ESCAPABLE or ch.isspace() is False and not ch.isalnum()


def _find_label_end(src: str, start: int) -> int:
    level = 1
    i = start + 1
    while i < len(src):
        ch = src[i]
        if ch == "\\" and i + 1 < len(src):
            i += 2
            continue
        if ch == "[":
            level += 1
        elif ch == "]":
            level -= 1
            if level == 0:
                return i
        i += 1
    return -1


def _parse_destination(src: str, pos: int) -> tuple[str, int] | None:
    start = pos
    if pos < len(src) and src[pos] == "<":
        pos += 1
        while pos < len(src) and src[pos] != ">":
            if src[pos] in "\n\r" or src[pos] == "<":
                return None
            if src[pos] == "\\" and pos + 1 < len(src):
                pos += 2
            else:
                pos += 1
        if pos >= len(src):
            return None
        return src[start + 1 : pos], pos + 1
    depth = 0
    while pos < len(src):
        ch = src[pos]
        if ch == "\\" and pos + 1 < len(src):
            pos += 2
            continue
        if ch.isspace() or ord(ch) < 0x20:
            break
        if ch == "(":
            depth += 1
            if depth > 32:
                return None
        elif ch == ")":
            if depth == 0:
                break
            depth -= 1
        pos += 1
    if pos == start or depth != 0:
        return None
    return src[start:pos], pos


def _parse_title(src: str, pos: int) -> tuple[str, int] | None:
    if pos >= len(src) or src[pos] not in "\"'(":
        return None
    opener = src[pos]
    closer = ")" if opener == "(" else opener
    i = pos + 1
    while i < len(src):
        ch = src[i]
        if ch == "\\" and i + 1 < len(src):
            i += 2
            continue
        if ch == closer:
            return src[pos + 1 : i], i + 1
        if opener == "(" and ch == "(":
            return None
        i += 1
    return None


def _parse_inline_link(src: str, label_end: int) -> tuple[str, str | None, int] | None:
    pos = label_end + 1
    if pos >= len(src) or src[pos] != "(":
        return None
    pos += 1
    while pos < len(src) and src[pos] in " \t\n":
        pos += 1
    dest = _parse_destination(src, pos)
    if dest is None:
        return None
    href, pos = dest
    ws_start = pos
    while pos < len(src) and src[pos] in " \t\n":
        pos += 1
    title: str | None = None
    if pos < len(src) and pos != ws_start:
        parsed_title = _parse_title(src, pos)
        if parsed_title is not None:
            title, pos = parsed_title
            while pos < len(src) and src[pos] in " \t\n":
                pos += 1
    if pos >= len(src) or src[pos] != ")":
        return None
    return _unescape(href), _unescape(title) if title else None, pos + 1


def _unescape(value: str) -> str:
    out: list[str] = []
    i = 0
    while i < len(value):
        if value[i] == "\\" and i + 1 < len(value) and value[i + 1] in _ESCAPABLE:
            out.append(value[i + 1])
            i += 2
        else:
            out.append(value[i])
            i += 1
    return html.unescape("".join(out))


def _add_text(tokens: list[_Tok], value: str) -> None:
    if not value:
        return
    if tokens and tokens[-1].type == "text" and not tokens[-1].delimiter:
        tokens[-1].content += value
    else:
        tokens.append(_Tok("text", value))


def _tokenize(
    src: str,
    references: dict[str, dict[str, Any]],
    unresolved: set[str],
    *,
    allow_links: bool = True,
    depth: int = 0,
    max_depth: int = 128,
) -> tuple[list[_Tok], list[_Delimiter]]:
    tokens: list[_Tok] = []
    delimiters: list[_Delimiter] = []
    i = 0
    while i < len(src):
        ch = src[i]
        if ch == "\\":
            if i + 1 < len(src) and src[i + 1] in "\r\n":
                crlf = (
                    src[i + 1] == "\r"
                    and i + 2 < len(src)
                    and src[i + 2] == "\n"
                )
                tokens.append(_Tok("hardbreak"))
                i += 3 if crlf else 2
                while i < len(src) and src[i] in " \t":
                    i += 1
                continue
            if i + 1 < len(src) and src[i + 1] in _ESCAPABLE:
                _add_text(tokens, src[i + 1])
                i += 2
            else:
                _add_text(tokens, "\\")
                i += 1
            continue
        if ch == "`":
            parsed = _parse_code_span(src, i)
            if parsed is None:
                _add_text(tokens, "`")
                i += 1
            else:
                value, i = parsed
                tokens.append(_Tok("code_inline", value))
            continue
        if ch in "*_":
            length, can_open, can_close = _scan_delims(src, i, ch)
            for _ in range(length):
                tokens.append(_Tok("text", ch, delimiter=True))
                delimiters.append(
                    _Delimiter(ch, length, len(tokens) - 1, can_open, can_close)
                )
            i += length
            continue
        if ch == "!" and i + 1 < len(src) and src[i + 1] == "[" and allow_links:
            image = _scan_link(
                src, i + 2, references, unresolved, image=True,
                depth=depth, max_depth=max_depth,
            )
            if image is not None:
                end, toks = image
                tokens.extend(toks)
                i = end
                continue
            _add_text(tokens, "!")
            i += 1
            continue
        if ch == "[" and allow_links:
            link = _scan_link(
                src, i + 1, references, unresolved, image=False,
                depth=depth, max_depth=max_depth,
            )
            if link is not None:
                end, toks = link
                tokens.extend(toks)
                i = end
                continue
        if ch == "<":
            match = _AUTOLINK_RE.match(src, i)
            if match:
                href = _unescape(match.group(1))
                tokens.append(_Tok("link_open", attrs={"destination": href}))
                _add_text(tokens, href)
                tokens.append(_Tok("link_close", nesting=-1))
                i = match.end()
                continue
            match = _EMAIL_RE.match(src, i)
            if match:
                address = match.group(1)
                tokens.append(
                    _Tok("link_open", attrs={"destination": "mailto:" + address})
                )
                _add_text(tokens, address)
                tokens.append(_Tok("link_close", nesting=-1))
                i = match.end()
                continue
            match = _HTML_RE.match(src, i)
            if match:
                tokens.append(_Tok("html_inline", match.group(0)))
                i = match.end()
                continue
            _add_text(tokens, "<")
            i += 1
            continue
        if ch == "&":
            match = _ENTITY_RE.match(src, i)
            if match:
                decoded = html.unescape(match.group(0))
                _add_text(tokens, decoded)
                i = match.end()
                continue
            _add_text(tokens, "&")
            i += 1
            continue
        if ch in "\r\n":
            if ch == "\r" and i + 1 < len(src) and src[i + 1] == "\n":
                i += 1
            hard = False
            if tokens and tokens[-1].type == "text":
                content = tokens[-1].content
                spaces = len(content) - len(content.rstrip(" "))
                if spaces >= 2:
                    tokens[-1].content = content[:-spaces]
                    hard = True
                elif spaces == 1:
                    tokens[-1].content = content[:-1]
            tokens.append(_Tok("hardbreak" if hard else "softbreak"))
            i += 1
            while i < len(src) and src[i] in " \t":
                i += 1
            continue
        nxt = i + 1
        while nxt < len(src) and src[nxt] not in "\\`*_[]!<&\r\n":
            nxt += 1
        _add_text(tokens, src[i:nxt])
        i = nxt
    return tokens, delimiters


def _parse_code_span(src: str, start: int) -> tuple[str, int] | None:
    run = start
    while run < len(src) and src[run] == "`":
        run += 1
    length = run - start
    search = run
    while True:
        found = src.find("`" * length, search)
        if found < 0:
            return None
        before_ok = found == 0 or src[found - 1] != "`"
        end = found + length
        after_ok = end >= len(src) or src[end] != "`"
        if before_ok and after_ok:
            value = src[run:found].replace("\r\n", "\n").replace("\r", "\n")
            value = value.replace("\n", " ")
            if (
                len(value) >= 2
                and value.startswith(" ")
                and value.endswith(" ")
                and value.strip(" ") != ""
            ):
                value = value[1:-1]
            return value, end
        search = found + 1


def _scan_link(
    src: str,
    label_start: int,
    references: dict[str, dict[str, Any]],
    unresolved: set[str],
    *,
    image: bool,
    depth: int,
    max_depth: int,
) -> tuple[int, list[_Tok]] | None:
    label_end = _find_label_end(src, label_start - 1)
    if label_end < 0:
        return None
    label_text = src[label_start:label_end]
    inline = _parse_inline_link(src, label_end)
    end = label_end + 1
    dest: str | None = None
    title: str | None = None
    label: str | None = None
    full_ref = False

    if inline is not None:
        dest, title, end = inline
    else:
        pos = label_end + 1
        if pos < len(src) and src[pos] == "[":
            second_end = _find_label_end(src, pos)
            if second_end < 0:
                return None
            second = src[pos + 1 : second_end]
            label = normalize_label(second or label_text)
            end = second_end + 1
            full_ref = True
        else:
            label = normalize_label(label_text)
        if not label or len(label) > 999:
            return None
        ref = references.get(label)
        if ref is None:
            if full_ref or label_text.strip():
                unresolved.add(label)
            return None
        dest = str(ref["destination"])
        title = ref.get("title")

    if depth + 1 > max_depth:
        raise InlineDepthError("inline nesting exceeds max_depth")
    inner, _ = _tokenize(
        label_text,
        references,
        unresolved,
        allow_links=False,
        depth=depth + 1,
        max_depth=max_depth,
    )
    attrs: dict[str, Any] = {"destination": dest}
    if title:
        attrs["title"] = title
    kind = "image" if image else "link"
    return end, [
        _Tok(kind + "_open", attrs=attrs),
        *inner,
        _Tok(kind + "_close", nesting=-1),
    ]


class InlineDepthError(ValueError):
    pass


def _balance(delimiters: list[_Delimiter]) -> None:
    if not delimiters:
        return
    openers_bottom: dict[str, list[int]] = {}
    header = 0
    last_token = -2
    jumps = [0] * len(delimiters)
    closer_idx = 0
    while closer_idx < len(delimiters):
        closer = delimiters[closer_idx]
        if (
            delimiters[header].marker != closer.marker
            or last_token != closer.token - 1
        ):
            header = closer_idx
        last_token = closer.token
        if not closer.can_close:
            closer_idx += 1
            continue
        bottom = openers_bottom.setdefault(closer.marker, [-1] * 6)
        min_opener = bottom[(3 if closer.can_open else 0) + closer.length % 3]
        opener_idx = header - jumps[header] - 1
        new_min = opener_idx
        while opener_idx > min_opener:
            opener = delimiters[opener_idx]
            if opener.marker != closer.marker:
                opener_idx -= jumps[opener_idx] + 1
                continue
            if opener.can_open and opener.end < 0:
                odd = (
                    (opener.can_close or closer.can_open)
                    and (opener.length + closer.length) % 3 == 0
                    and (opener.length % 3 != 0 or closer.length % 3 != 0)
                )
                if not odd:
                    previous_jump = (
                        jumps[opener_idx - 1] + 1
                        if opener_idx > 0 and not delimiters[opener_idx - 1].can_open
                        else 0
                    )
                    jumps[closer_idx] = closer_idx - opener_idx + previous_jump
                    jumps[opener_idx] = previous_jump
                    closer.can_open = False
                    opener.end = closer_idx
                    opener.can_close = False
                    new_min = -1
                    last_token = -2
                    break
            opener_idx -= jumps[opener_idx] + 1
        if new_min != -1:
            bottom[(3 if closer.can_open else 0) + closer.length % 3] = new_min
        closer_idx += 1


def _mark_emphasis(tokens: list[_Tok], delimiters: list[_Delimiter]) -> None:
    i = len(delimiters) - 1
    while i >= 0:
        start = delimiters[i]
        if start.marker not in "*_" or start.end < 0:
            i -= 1
            continue
        end = delimiters[start.end]
        strong = (
            i > 0
            and delimiters[i - 1].end == start.end + 1
            and delimiters[i - 1].marker == start.marker
            and delimiters[i - 1].token == start.token - 1
            and delimiters[start.end + 1].token == end.token + 1
        )
        kind = "strong" if strong else "em"
        tokens[start.token].type = kind + "_open"
        tokens[start.token].content = ""
        tokens[end.token].type = kind + "_close"
        tokens[end.token].content = ""
        tokens[end.token].nesting = -1
        if strong:
            tokens[delimiters[i - 1].token].content = ""
            tokens[delimiters[start.end + 1].token].content = ""
            i -= 1
        i -= 1


def _tokens_to_nodes(tokens: list[_Tok]) -> list[Node]:
    root: list[Node] = []
    stack: list[tuple[str, Node]] = []

    def append(node: Node) -> None:
        if stack:
            stack[-1][1].append(node)
        else:
            root.append(node)

    for token in tokens:
        kind = token.type
        if kind == "text":
            if token.content:
                append(Node("text", {"value": token.content}))
            continue
        if kind == "code_inline":
            append(Node("code_inline", {"value": token.content}))
            continue
        if kind in ("softbreak", "hardbreak"):
            append(Node(kind))
            continue
        if kind == "html_inline":
            append(Node("html_inline", {"value": token.content}))
            continue
        if kind.endswith("_open"):
            node_type = kind[:-5]
            node = Node(node_type, dict(token.attrs or {}))
            append(node)
            stack.append((node_type, node))
            continue
        if kind.endswith("_close"):
            node_type = kind[:-6]
            for index in range(len(stack) - 1, -1, -1):
                if stack[index][0] == node_type:
                    del stack[index:]
                    break
    return root


def parse_inline(
    src: str,
    references: dict[str, dict[str, Any]],
    *,
    max_depth: int = 128,
) -> tuple[list[Node], set[str]]:
    """Parse inline content and report not-yet-resolved reference labels."""

    tokens, unresolved = parse_inline_tokens(
        src,
        references,
        max_depth=max_depth,
    )
    return _tokens_to_nodes(tokens), unresolved


def parse_inline_tokens(
    src: str,
    references: dict[str, dict[str, Any]],
    *,
    max_depth: int = 128,
) -> tuple[list[_Tok], set[str]]:
    unresolved: set[str] = set()
    tokens, delimiters = _tokenize(
        src,
        references,
        unresolved,
        max_depth=max_depth,
    )
    _balance(delimiters)
    _mark_emphasis(tokens, delimiters)
    return tokens, unresolved
