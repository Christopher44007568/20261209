"""AST, event, and error records shared by all parser entry points."""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
from typing import Any, Iterable, Iterator, Mapping


class ParseError(ValueError):
    """A deterministic parser error at an absolute UTF-8 byte offset."""

    def __init__(
        self,
        code: str,
        message: str,
        offset: int,
        line: int,
        column: int,
    ) -> None:
        self.code = code
        self.message = message
        self.offset = max(0, int(offset))
        self.line = max(1, int(line))
        self.column = max(1, int(column))
        super().__init__(
            f"{message} at line {self.line}, column {self.column} "
            f"(byte {self.offset})"
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "message": self.message,
            "offset": self.offset,
            "line": self.line,
            "column": self.column,
        }


@dataclass(slots=True)
class Diagnostic:
    """A non-fatal, position-stable issue in non-strict mode."""

    code: str
    message: str
    offset: int
    line: int
    column: int
    fatal: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "message": self.message,
            "offset": self.offset,
            "line": self.line,
            "column": self.column,
            "fatal": self.fatal,
        }


@dataclass(frozen=True, slots=True)
class Event:
    """One normalized parse event.

    ``attrs`` only contains JSON scalar/list values.  Text events may be split
    differently by a producer, so canonicalization coalesces adjacent text.
    """

    kind: str
    node_type: str | None = None
    attrs: Mapping[str, Any] | None = None
    value: str | None = None
    offset: int = -1

    def to_dict(self) -> dict[str, Any]:
        result: dict[str, Any] = {"kind": self.kind}
        if self.node_type is not None:
            result["type"] = self.node_type
        if self.attrs:
            result["attrs"] = dict(self.attrs)
        if self.value is not None:
            result["value"] = self.value
        if self.offset >= 0:
            result["offset"] = self.offset
        return result


@dataclass(slots=True)
class Node:
    """A canonical AST node. Children are ordered."""

    type: str
    attrs: dict[str, Any] = field(default_factory=dict)
    children: list["Node"] = field(default_factory=list)

    def append(self, child: "Node") -> None:
        self.children.append(child)

    def to_dict(self, *, merge_text: bool = True) -> dict[str, Any]:
        children = [child.to_dict(merge_text=merge_text) for child in self.children]
        if merge_text:
            merged: list[dict[str, Any]] = []
            for child in children:
                if (
                    child.get("type") == "text"
                    and merged
                    and merged[-1].get("type") == "text"
                ):
                    previous = merged[-1].setdefault("attrs", {})
                    current = child.get("attrs", {})
                    previous["value"] = (
                        previous.get("value", "") + current.get("value", "")
                    )
                else:
                    merged.append(child)
            children = merged
        result: dict[str, Any] = {"type": self.type}
        if self.attrs:
            result["attrs"] = dict(self.attrs)
        if children:
            result["children"] = children
        return result


@dataclass(slots=True)
class Document:
    """Final abstract syntax tree and link-reference namespace."""

    root: Node
    references: dict[str, dict[str, str | None]]
    diagnostics: list[Diagnostic] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": "document",
            "children": self.root.to_dict().get("children", []),
            "references": {
                label: {
                    "destination": ref["destination"],
                    "title": ref.get("title"),
                }
                for label, ref in sorted(self.references.items())
            },
            "diagnostics": [item.to_dict() for item in self.diagnostics],
        }

    @property
    def children(self) -> list[Node]:
        return self.root.children

    def canonical_json(self) -> str:
        return canonical_json(self.to_dict())

    def digest(self) -> str:
        return hashlib.sha256(self.canonical_json().encode("utf-8")).hexdigest()


def canonical_json(value: Any) -> str:
    """Stable JSON: sorted keys, no insignificant whitespace."""

    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def coalesce_events(events: Iterable[Event]) -> list[dict[str, Any]]:
    """Canonical event representation, independent of text-event splitting."""

    output: list[dict[str, Any]] = []
    for event in events:
        item = event.to_dict()
        if (
            item["kind"] == "text"
            and output
            and output[-1]["kind"] == "text"
            and output[-1].get("offset", -1) == item.get("offset", -1)
        ):
            output[-1]["value"] = output[-1].get("value", "") + item.get("value", "")
        else:
            output.append(item)
    return output


def event_digest(events: Iterable[Event]) -> str:
    payload = canonical_json(coalesce_events(events))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def iter_children(node: Node) -> Iterator[Node]:
    yield from node.children
