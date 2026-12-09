"""Incremental CommonMark block parser and public entry points."""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from pathlib import Path
from typing import Any, Callable, Iterator

from .inline import (
    InlineDepthError,
    _parse_destination,
    _parse_title,
    _unescape,
    normalize_label,
    parse_inline,
    parse_inline_tokens,
)
from .model import Diagnostic, Document, Event, Node, ParseError


DEFAULT_CHUNK_SIZE = 64 * 1024
_STREAM_CHUNK_SIZE = 4 * 1024
_EVENT_VERSION = 1
_FENCE_OPEN_RE = re.compile(r"^( {0,3})(`{3,}|~{3,})(.*)$")
_FENCE_CLOSE_RE = re.compile(r"^ {0,3}(`{3,}|~{3,})[ \t]*$")
_ATX_RE = re.compile(r"^( {0,3})(#{1,6})(?:[ \t]+(.*)|[ \t]*)$")
_LIST_RE = re.compile(
    r"^( {0,3})(?:([-+*])|([0-9]{1,9})([.)]))([ \t]+|$)"
)
_REF_START_RE = re.compile(r"^( {0,3})\[([^\]\n]{1,999})\]:")
_INLINE_SENSITIVE_RE = re.compile(r"[\\`*_\[\]!<&\r\n]")
_ORDERED_MARKER_RE = re.compile(r"^[0-9]{1,9}[.)](?:[ \t]|$)")
_EARLY_PARAGRAPH_BYTES = 64 * 1024


@dataclass(slots=True)
class ParserOptions:
    max_depth: int = 128
    strict: bool = False
    max_line_bytes: int = 16 * 1024 * 1024


@dataclass(slots=True)
class _ListCtx:
    ordered: bool
    marker: str
    marker_indent: int
    content_indent: int
    start_number: int
    node: Node | None
    item_node: Node | None
    offset: int
    item_open: bool = False


@dataclass(slots=True)
class _Paragraph:
    parts: list[str]
    offset: int
    line: int
    node: Node | None
    parent: Node | None
    streamed: bool = False
    pending: str | None = None


@dataclass(slots=True)
class _Fence:
    marker: str
    length: int
    indent: int
    info: str
    offset: int
    line: int
    node: Node | None
    parent: Node | None
    content: list[str] = field(default_factory=list)


@dataclass(slots=True)
class _DeferredInline:
    raw: str
    offset: int
    node: Node | None
    end_type: str
    labels: frozenset[str]


def _indent_width(line: str) -> tuple[int, int]:
    column = 0
    index = 0
    while index < len(line) and line[index] in " \t":
        if line[index] == "\t":
            column += 4 - column % 4
        else:
            column += 1
        index += 1
    return column, index


def _expand_tabs(line: str) -> str:
    if "\t" not in line:
        return line
    out: list[str] = []
    column = 0
    for ch in line:
        if ch == "\t":
            width = 4 - column % 4
            out.append(" " * width)
            column += width
        else:
            out.append(ch)
            column += 1
    return "".join(out)


class MarkdownParser:
    """Push parser. ``feed*`` returns only events completed by that chunk."""

    def __init__(
        self,
        options: ParserOptions | None = None,
        *,
        build_ast: bool = True,
        _references: dict[str, dict[str, Any]] | None = None,
    ) -> None:
        self.options = options or ParserOptions()
        self.build_ast = build_ast
        self._root: Node | None = Node("document") if build_ast else None
        self._references: dict[str, dict[str, Any]] = dict(_references or {})
        self._diagnostics: list[Diagnostic] = []

        self._pending = bytearray()
        self._pending_offset = 0
        self._line_start = 0
        self._line_number = 1
        self._input_offset = 0
        self._available_offset = 0
        self._after_cr = False

        self._paragraph: _Paragraph | None = None
        self._fence: _Fence | None = None
        self._lists: list[_ListCtx] = []
        self._blank_seen = False
        self._started = False
        self._finished = False

        self._out: list[Event] = []
        self._sink: Callable[[Event], None] | None = None
        self._deferred = False
        self._queue: list[Event | _DeferredInline] = []

    @property
    def references(self) -> dict[str, dict[str, Any]]:
        return self._references

    @property
    def diagnostics(self) -> list[Diagnostic]:
        return list(self._diagnostics)

    def _write(self, event: Event) -> None:
        if self._deferred:
            self._queue.append(event)
        elif self._sink is not None:
            self._sink(event)
        else:
            self._out.append(event)

    def _start_document(self) -> None:
        if not self._started:
            self._started = True
            self._write(
                Event(
                    "document_start",
                    attrs={"version": _EVENT_VERSION},
                    offset=0,
                )
            )

    def feed(self, data: str | bytes) -> list[Event]:
        self._out = []
        self._sink = None
        self.feed_into(data, self._out.append)
        return self._out

    def feed_into(self, data: str | bytes, emit: Callable[[Event], None]) -> None:
        if self._finished:
            raise ValueError("parser is already finished")
        old_sink = self._sink
        self._sink = emit
        try:
            self._start_document()
            self._feed_bytes(data.encode("utf-8") if isinstance(data, str) else data)
        finally:
            self._sink = old_sink

    def finish(self) -> list[Event]:
        self._out = []
        self._sink = None
        self.finish_into(self._out.append)
        return self._out

    def finish_into(self, emit: Callable[[Event], None]) -> None:
        if self._finished:
            return
        old_sink = self._sink
        self._sink = emit
        try:
            if not self._started:
                self._start_document()
            if self._pending:
                self._consume_pending(final=True)
            self._close_fence(eof=True)
            self._finish_paragraph()
            self._close_lists_to(0)
            self._flush_deferred()
            self._write(Event("document_end", attrs={"version": _EVENT_VERSION}))
            self._finished = True
        finally:
            self._sink = old_sink

    close = finish

    def _feed_bytes(self, data: bytes) -> None:
        base = self._input_offset
        n = len(data)
        self._available_offset = base + n
        i = 0
        if self._after_cr:
            self._after_cr = False
            if n and data[0] == 0x0A:
                i = 1
                self._line_start = base + i
        while i < n:
            if not self._pending:
                self._pending_offset = self._line_start
            lf = data.find(b"\n", i)
            cr = data.find(b"\r", i)
            candidates = [pos for pos in (lf, cr) if pos >= 0]
            if not candidates:
                self._pending.extend(data[i:])
                self._maybe_start_early_paragraph()
                break
            end = min(candidates)
            self._pending.extend(data[i:end])
            self._maybe_start_early_paragraph()
            self._consume_pending(final=False, has_newline=True)
            if data[end] == 0x0D:
                if end + 1 < n:
                    if data[end + 1] == 0x0A:
                        end += 1
                else:
                    self._after_cr = True
            self._line_start = base + end + 1
            self._line_number += 1
            i = end + 1
        self._input_offset = base + n

    def _maybe_start_early_paragraph(self) -> None:
        if (
            self._paragraph is not None
            or self._fence is not None
            or self._lists
            or len(self._pending) < _EARLY_PARAGRAPH_BYTES
        ):
            return
        prefix = bytes(self._pending[:2048])
        try:
            sample = prefix.decode("utf-8", "strict")
        except UnicodeDecodeError:
            return
        sample = _expand_tabs(sample)
        stripped = sample[min(_indent_width(sample)[0], 3):]
        if stripped.startswith(("```", "~~~", "#", ">", "[", "<")):
            return
        if _ORDERED_MARKER_RE.match(stripped):
            return
        if stripped.startswith(("- ", "+ ", "* ")):
            return
        parent = self._current_parent()
        node = None
        if self.build_ast:
            node = Node("paragraph")
            self._attach(node, parent)
        self._paragraph = _Paragraph(
            [], self._pending_offset, self._line_number, node, parent
        )
        self._write(
            Event("block_start", "paragraph", offset=self._pending_offset)
        )

    def _consume_pending(self, *, final: bool, has_newline: bool = False) -> None:
        raw = bytes(self._pending)
        self._pending.clear()
        offset = self._pending_offset
        self._pending_offset = self._line_start
        try:
            text = raw.decode("utf-8", "strict")
        except UnicodeDecodeError as exc:
            prefix = raw[: exc.start].decode("utf-8", "ignore")
            column = len(prefix) + 1
            error = ParseError(
                "invalid_utf8",
                "invalid UTF-8 sequence",
                offset + exc.start,
                self._line_number,
                column,
            )
            raise error
        if len(raw) > self.options.max_line_bytes:
            self._issue(
                "line_too_long",
                "physical line exceeds max_line_bytes",
                offset,
                self._line_number,
                1,
                fatal=True,
            )
        text = text.replace("\x00", "\ufffd").replace("\r\n", "\n").replace("\r", "\n")
        text = _expand_tabs(text)
        self._process_line(text, offset, self._line_number, has_newline)
        if final:
            self._line_start = self._input_offset

    def _issue(
        self,
        code: str,
        message: str,
        offset: int,
        line: int,
        column: int,
        *,
        fatal: bool = False,
    ) -> None:
        offset = min(max(offset, 0), self._available_offset)
        diag = Diagnostic(code, message, offset, line, column, fatal)
        self._diagnostics.append(diag)
        if fatal or self.options.strict:
            raise ParseError(code, message, offset, line, column)
        self._write(Event("diagnostic", attrs=diag.to_dict()))

    def _process_line(
        self, text: str, offset: int, line_no: int, has_newline: bool
    ) -> None:
        if self._fence is not None:
            self._process_fence_line(text, offset, line_no, has_newline)
            return
        if not text or not text.strip(" \t"):
            self._finish_paragraph()
            self._blank_seen = True
            return

        if self._paragraph is not None:
            if self._paragraph_interrupted(text):
                self._finish_paragraph()
            else:
                self._append_paragraph(
                    self._paragraph_continuation(text), has_newline
                )
                return

        if self._blank_seen:
            self._blank_seen = False
            if self._lists:
                ctx = self._lists[-1]
                indent, _ = _indent_width(text)
                marker_here = self._match_list_marker(text, absolute=0)
                if indent < ctx.content_indent and marker_here is None:
                    self._close_lists_to(0)

        self._process_block_start(text, offset, line_no, has_newline)

    def _paragraph_interrupted(self, text: str) -> bool:
        local = self._local_line(text, for_interrupt=True)
        if not local:
            return False
        if _FENCE_OPEN_RE.match(local) or _ATX_RE.match(local):
            return True
        if self._match_list_marker(local, absolute=0) is not None:
            return True
        return False

    def _local_line(self, text: str, *, for_interrupt: bool = False) -> str:
        if not self._lists:
            return text
        ctx = self._lists[-1]
        indent, _ = _indent_width(text)
        if indent >= ctx.content_indent:
            return text[ctx.content_indent:]
        if for_interrupt:
            return text
        return text[ctx.marker_indent:]

    def _paragraph_continuation(self, text: str) -> str:
        if self._lists:
            ctx = self._lists[-1]
            indent, _ = _indent_width(text)
            remove = min(indent, ctx.content_indent, 3)
            return text[remove:]
        indent, _ = _indent_width(text)
        return text[min(indent, 3):]

    def _match_list_marker(
        self, local: str, *, absolute: int
    ) -> tuple[bool, str, int, int, int, int] | None:
        match = _LIST_RE.match(local)
        if not match:
            return None
        marker_indent = absolute + len(match.group(1))
        ordered = match.group(3) is not None
        marker = match.group(2) if not ordered else match.group(4)
        number = int(match.group(3) or 1)
        token_width = 1 if not ordered else len(match.group(3)) + 1
        spaces = len(match.group(5))
        if spaces == 0 or spaces > 4:
            spaces = 1
        content_start = len(match.group(1)) + token_width + spaces
        content_indent = marker_indent + token_width + spaces
        return (
            ordered,
            marker or "",
            number,
            content_indent,
            content_start,
            marker_indent,
        )

    def _process_block_start(
        self, text: str, offset: int, line_no: int, has_newline: bool
    ) -> None:
        local_base = 0
        if self._lists:
            ctx = self._lists[-1]
            indent, _ = _indent_width(text)
            if indent >= ctx.content_indent:
                local_base = ctx.content_indent
                local = text[local_base:]
                marker = self._match_list_marker(
                    local, absolute=local_base
                )
            else:
                local = text
                marker = self._match_list_marker(local, absolute=0)
        else:
            local = text
            marker = self._match_list_marker(local, absolute=0)

        if marker is not None:
            self._open_list_item(
                marker, local, local_base, offset, line_no, text, has_newline
            )
            return

        if self._lists:
            ctx = self._lists[-1]
            indent, _ = _indent_width(text)
            if indent < ctx.content_indent:
                self._close_lists_to(0)
                self._process_block_start(text, offset, line_no, has_newline)
                return
            local_base = ctx.content_indent
            local = text[local_base:]
        else:
            indent, _ = _indent_width(text)
            local_base = min(indent, 3)
            local = text[local_base:]

        if self._try_reference(local, offset, line_no):
            return
        fence = _FENCE_OPEN_RE.match(local)
        if fence and not (
            fence.group(2).startswith("`") and "`" in fence.group(3)
        ):
            self._open_fence(fence, local, offset, line_no)
            return
        heading = _ATX_RE.match(local)
        if heading:
            self._emit_heading(heading, offset, line_no)
            return
        self._start_paragraph(local, offset, line_no, has_newline)

    def _current_parent(self) -> Node | None:
        if self._lists and self._lists[-1].item_node is not None:
            return self._lists[-1].item_node
        return self._root

    def _attach(self, node: Node | None, parent: Node | None) -> None:
        if node is not None and parent is not None:
            parent.append(node)

    def _open_list_item(
        self,
        marker: tuple[bool, str, int, int, int, int],
        local: str,
        local_base: int,
        offset: int,
        line_no: int,
        text: str,
        has_newline: bool,
    ) -> None:
        ordered, marker_char, number, content_indent, content_start, marker_indent = marker
        self._finish_paragraph()
        while self._lists and marker_indent < self._lists[-1].marker_indent:
            self._close_list(self._lists[-1])
        if (
            self._lists
            and marker_indent == self._lists[-1].marker_indent
            and self._lists[-1].ordered == ordered
            and self._lists[-1].marker == marker_char
        ):
            ctx = self._lists[-1]
            self._close_item(ctx)
            ctx.content_indent = content_indent
            ctx.offset = offset
            self._new_item(ctx, number, offset, line_no)
        elif (
            self._lists
            and marker_indent >= self._lists[-1].content_indent
        ):
            self._open_list(
                ordered,
                marker_char,
                number,
                content_indent,
                marker_indent,
                offset,
                line_no,
                parent=self._current_parent(),
            )
        else:
            if self._lists:
                self._close_lists_to(0)
            self._open_list(
                ordered,
                marker_char,
                number,
                content_indent,
                marker_indent,
                offset,
                line_no,
                parent=self._current_parent(),
            )

        content = local[content_start:]
        if content:
            synthetic = " " * (local_base + content_start) + content
            self._process_block_start(synthetic, offset, line_no, has_newline)

    def _open_list(
        self,
        ordered: bool,
        marker: str,
        number: int,
        content_indent: int,
        marker_indent: int,
        offset: int,
        line_no: int,
        *,
        parent: Node | None,
    ) -> None:
        if len(self._lists) + 1 > self.options.max_depth:
            self._issue(
                "max_depth_exceeded",
                "list nesting exceeds max_depth",
                offset,
                line_no,
                1,
                fatal=True,
            )
        node = None
        if self.build_ast:
            attrs: dict[str, Any] = {"ordered": ordered, "marker": marker}
            if ordered:
                attrs["start"] = number
            node = Node("list", attrs)
            self._attach(node, parent)
        self._write(
            Event(
                "block_start",
                "list",
                attrs={"ordered": ordered, "marker": marker, "start": number},
                offset=offset,
            )
        )
        ctx = _ListCtx(
            ordered,
            marker,
            marker_indent,
            content_indent,
            number,
            node,
            None,
            offset,
        )
        self._lists.append(ctx)
        self._new_item(ctx, number, offset, line_no)

    def _new_item(
        self, ctx: _ListCtx, number: int, offset: int, line_no: int
    ) -> None:
        node = None
        if self.build_ast:
            node = Node("list_item", {"marker": ctx.marker})
            self._attach(node, ctx.node)
        ctx.item_node = node
        ctx.item_open = True
        attrs = {"marker": ctx.marker}
        if ctx.ordered:
            attrs["number"] = number
        self._write(
            Event("block_start", "list_item", attrs=attrs, offset=offset)
        )

    def _close_item(self, ctx: _ListCtx) -> None:
        self._finish_paragraph()
        if ctx.item_open:
            self._write(Event("block_end", "list_item", offset=ctx.offset))
            ctx.item_open = False
        ctx.item_node = None

    def _close_list(self, ctx: _ListCtx) -> None:
        self._finish_paragraph()
        self._close_item(ctx)
        self._write(Event("block_end", "list", offset=ctx.offset))
        if self._lists:
            self._lists.pop()

    def _close_lists_to(self, count: int) -> None:
        while len(self._lists) > count:
            self._close_list(self._lists[-1])

    def _start_paragraph(
        self, text: str, offset: int, line_no: int, has_newline: bool
    ) -> None:
        parent = self._current_parent()
        node = None
        if self.build_ast:
            node = Node("paragraph")
            self._attach(node, parent)
        self._paragraph = _Paragraph([text], offset, line_no, node, parent)
        self._write(Event("block_start", "paragraph", offset=offset))
        if not self.build_ast and not _INLINE_SENSITIVE_RE.search(text):
            self._paragraph.parts.clear()
            self._paragraph.streamed = True
            self._paragraph.pending = text

    def _append_paragraph(self, text: str, has_newline: bool) -> None:
        paragraph = self._paragraph
        assert paragraph is not None
        if (
            paragraph.streamed
            and not self.build_ast
            and not _INLINE_SENSITIVE_RE.search(text)
        ):
            if paragraph.pending is not None:
                self._emit_plain_line(paragraph.pending, True)
            paragraph.pending = text
            return
        if paragraph.streamed:
            if paragraph.pending is not None:
                self._emit_plain_line(paragraph.pending, True)
                paragraph.pending = None
            paragraph.streamed = False
        paragraph.parts.append(text)

    def _emit_plain_line(self, text: str, has_newline: bool) -> None:
        if not has_newline:
            if text:
                self._write(Event("text", value=text))
            return
        spaces = len(text) - len(text.rstrip(" "))
        hard = spaces >= 2
        if spaces >= 2:
            text = text[:-spaces]
        elif spaces == 1:
            text = text[:-1]
        if text:
            self._write(Event("text", value=text))
        self._write(Event("hardbreak" if hard else "softbreak"))

    def _finish_paragraph(self) -> None:
        paragraph = self._paragraph
        if paragraph is None:
            return
        self._paragraph = None
        if paragraph.streamed and paragraph.pending is not None:
            self._emit_plain_line(paragraph.pending, False)
            paragraph.pending = None
        raw = "\n".join(paragraph.parts)
        self._emit_inline(
            raw, paragraph.offset, paragraph.line, paragraph.node, "paragraph"
        )

    def _emit_inline(
        self,
        raw: str,
        offset: int,
        line_no: int,
        node: Node | None,
        end_type: str,
    ) -> None:
        try:
            if node is None:
                tokens, unresolved = parse_inline_tokens(
                    raw, self._references, max_depth=self.options.max_depth
                )
                children = None
            else:
                children, unresolved = parse_inline(
                    raw, self._references, max_depth=self.options.max_depth
                )
                tokens = None
        except InlineDepthError as exc:
            self._issue(
                "max_depth_exceeded",
                str(exc),
                offset,
                line_no,
                1,
                fatal=True,
            )
            return
        if unresolved:
            self._deferred = True
            self._queue.append(
                _DeferredInline(
                    raw, offset, node, end_type, frozenset(unresolved)
                )
            )
            return
        if tokens is not None:
            self._emit_tokens(tokens)
        else:
            self._emit_nodes(children or [], node)
        if node is not None:
            node.children.extend(children or [])
        self._write(Event("block_end", end_type, offset=offset))

    def _emit_tokens(self, tokens: list[Any]) -> None:
        for token in tokens:
            kind = token.type
            if kind == "text":
                if token.content:
                    self._write(Event("text", value=token.content))
            elif kind in ("softbreak", "hardbreak"):
                self._write(Event(kind))
            elif kind in ("code_inline", "html_inline"):
                self._write(Event("inline", kind, attrs={"value": token.content}))
            elif kind.endswith("_open"):
                self._write(
                    Event(
                        "inline_start",
                        kind[:-5],
                        attrs=dict(token.attrs) if token.attrs else None,
                    )
                )
            elif kind.endswith("_close"):
                self._write(Event("inline_end", kind[:-6]))

    def _emit_nodes(self, nodes: list[Node], parent: Node | None) -> None:
        for node in nodes:
            if node.type == "text":
                self._write(Event("text", value=str(node.attrs.get("value", ""))))
            elif node.type in ("softbreak", "hardbreak"):
                self._write(Event(node.type))
            elif node.type in ("code_inline", "html_inline"):
                self._write(
                    Event("inline", node.type, attrs={"value": node.attrs.get("value", "")})
                )
            else:
                self._write(
                    Event(
                        "inline_start",
                        node.type,
                        attrs=dict(node.attrs) or None,
                    )
                )
                self._emit_nodes(node.children, node)
                self._write(Event("inline_end", node.type))

    def _flush_deferred(self) -> None:
        if not self._deferred:
            return
        queue = self._queue
        self._queue = []
        self._deferred = False
        for item in queue:
            if isinstance(item, _DeferredInline):
                if item.node is None:
                    tokens, _ = parse_inline_tokens(
                        item.raw,
                        self._references,
                        max_depth=self.options.max_depth,
                    )
                    self._emit_tokens(tokens)
                else:
                    children, _ = parse_inline(
                        item.raw,
                        self._references,
                        max_depth=self.options.max_depth,
                    )
                    self._emit_nodes(children, item.node)
                    item.node.children.extend(children)
                self._write(Event("block_end", item.end_type, offset=item.offset))
            else:
                self._write(item)

    def _try_reference(self, local: str, offset: int, line_no: int) -> bool:
        match = _REF_START_RE.match(local)
        if not match:
            return False
        rest = local[match.end():]
        pos = 0
        while pos < len(rest) and rest[pos] in " \t":
            pos += 1
        parsed = _parse_destination(rest, pos)
        if parsed is None:
            self._issue(
                "malformed_reference_definition",
                "reference definition has no valid destination",
                offset,
                line_no,
                len(match.group(1)) + 1,
            )
            return False
        destination, pos = parsed
        ws_start = pos
        while pos < len(rest) and rest[pos] in " \t":
            pos += 1
        title: str | None = None
        if pos < len(rest) and pos != ws_start:
            title_result = _parse_title(rest, pos)
            if title_result is None:
                self._issue(
                    "malformed_reference_definition",
                    "reference definition has an unterminated title",
                    offset,
                    line_no,
                    len(match.group(1)) + 1,
                )
                return False
            raw_title, pos = title_result
            title = _unescape(raw_title)
        if any(ch not in " \t" for ch in rest[pos:]):
            self._issue(
                "malformed_reference_definition",
                "trailing characters after reference definition",
                offset,
                line_no,
                len(match.group(1)) + 1,
            )
            return False
        label = normalize_label(_unescape(match.group(2)))
        if not label:
            return False
        accepted = label not in self._references
        if accepted:
            self._references[label] = {
                "destination": _unescape(destination),
                "title": title,
            }
        self._write(
            Event(
                "reference_definition",
                attrs={
                    "label": label,
                    "destination": _unescape(destination),
                    "title": title,
                    "accepted": accepted,
                },
                offset=offset,
            )
        )
        if accepted:
            self._flush_deferred_if_ready()
        return True

    def _flush_deferred_if_ready(self) -> None:
        if not self._deferred:
            return
        for item in self._queue:
            if isinstance(item, _DeferredInline):
                if any(label not in self._references for label in item.labels):
                    return
        self._flush_deferred()

    def _open_fence(
        self, match: re.Match[str], local: str, offset: int, line_no: int
    ) -> None:
        indent = len(match.group(1))
        marker_run = match.group(2)
        marker = marker_run[0]
        info = match.group(3).strip()
        parent = self._current_parent()
        node = None
        if self.build_ast:
            node = Node(
                "code_block",
                {"info": info, "marker": marker, "value": ""},
            )
            self._attach(node, parent)
        self._write(
            Event(
                "block_start",
                "code_block",
                attrs={"info": info, "marker": marker},
                offset=offset,
            )
        )
        self._fence = _Fence(
            marker,
            len(marker_run),
            indent,
            info,
            offset,
            line_no,
            node,
            parent,
        )

    def _process_fence_line(
        self, text: str, offset: int, line_no: int, has_newline: bool
    ) -> None:
        fence = self._fence
        assert fence is not None
        indent, _ = _indent_width(text)
        remove = 0
        if self._lists:
            remove = min(indent, self._lists[-1].content_indent)
        local = text[remove:]
        local_indent, _ = _indent_width(local)
        if local_indent <= fence.indent:
            local = local[local_indent:]
        else:
            local = local[fence.indent:]
        close = _FENCE_CLOSE_RE.match(local)
        if (
            close
            and close.group(1)[0] == fence.marker
            and len(close.group(1)) >= fence.length
        ):
            self._close_fence(eof=False)
            return
        value = local + ("\n" if has_newline else "")
        fence.content.append(value)
        self._write(Event("text", value=value, offset=fence.offset))

    def _close_fence(self, *, eof: bool) -> None:
        fence = self._fence
        if fence is None:
            return
        if eof:
            self._issue(
                "unclosed_fence",
                "fenced code block is not closed before end of input",
                fence.offset,
                fence.line,
                1,
            )
        value = "".join(fence.content)
        if fence.node is not None:
            fence.node.attrs["value"] = value
        self._write(Event("block_end", "code_block", offset=fence.offset))
        self._fence = None

    def _emit_heading(
        self, match: re.Match[str], offset: int, line_no: int
    ) -> None:
        level = len(match.group(2))
        content = match.group(3) or ""
        content = content.rstrip(" \t")
        if re.search(r"[ \t]+#+$", content):
            content = re.sub(r"[ \t]+#+$", "", content).rstrip(" \t")
        parent = self._current_parent()
        node = None
        if self.build_ast:
            node = Node("heading", {"level": level})
            self._attach(node, parent)
        self._write(
            Event(
                "block_start",
                "heading",
                attrs={"level": level},
                offset=offset,
            )
        )
        self._emit_inline(content, offset, line_no, node, "heading")

    @property
    def document(self) -> Document:
        if not self.build_ast:
            raise ValueError("parser was created with build_ast=False")
        if not self._finished:
            raise ValueError("document is available only after finish()")
        return Document(
            self._root or Node("document"),
            self._references,
            self._diagnostics,
        )


def _as_bytes(data: str | bytes) -> bytes:
    return data.encode("utf-8") if isinstance(data, str) else bytes(data)


def parse_document(
    source: str | bytes,
    *,
    options: ParserOptions | None = None,
    chunk_size: int | None = None,
) -> Document:
    """Parse a complete document, optionally through fixed-size byte chunks."""

    data = _as_bytes(source)
    parser = MarkdownParser(options)
    if chunk_size is None or chunk_size <= 0:
        parser.feed_into(data, lambda event: None)
    else:
        for start in range(0, len(data), chunk_size):
            parser.feed_into(data[start : start + chunk_size], lambda event: None)
    parser.finish_into(lambda event: None)
    return parser.document


def parse_events(
    source: str | bytes,
    *,
    options: ParserOptions | None = None,
    chunk_size: int | None = None,
) -> list[Event]:
    """Parse without retaining the AST and return the normalized event list."""

    data = _as_bytes(source)
    parser = MarkdownParser(options, build_ast=False)
    events: list[Event] = []
    sink = events.append
    if chunk_size is None or chunk_size <= 0:
        parser.feed_into(data, sink)
    else:
        for start in range(0, len(data), chunk_size):
            parser.feed_into(data[start : start + chunk_size], sink)
    parser.finish_into(sink)
    return events


def iter_events(
    source: str | bytes,
    *,
    options: ParserOptions | None = None,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
) -> Iterator[Event]:
    """Yield events as each chunk completes; no AST or event list is retained."""

    parser = MarkdownParser(options, build_ast=False)
    step = min(max(1, chunk_size), _STREAM_CHUNK_SIZE)
    for start in range(0, len(source), step):
        yield from parser.feed(source[start : start + step])
    yield from parser.finish()


def iter_file_events(
    path: str | Path,
    *,
    options: ParserOptions | None = None,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
) -> Iterator[Event]:
    """Stream a file from disk without materializing it."""

    parser = MarkdownParser(options, build_ast=False)
    with open(path, "rb") as handle:
        while True:
            chunk = handle.read(max(1, min(chunk_size, _STREAM_CHUNK_SIZE)))
            if not chunk:
                break
            yield from parser.feed(chunk)
    yield from parser.finish()


parse = parse_document
stream_events = iter_events
