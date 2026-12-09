"""Assemble interleaved tool-call fragments without relying on field order."""

from __future__ import annotations

import json
from dataclasses import dataclass
from enum import Enum
from io import StringIO
from typing import Any, Hashable


class AssemblyError(ValueError):
    """Base class for errors raised while assembling a tool call."""


class InvalidFragmentError(AssemblyError):
    """A fragment has an invalid slot, field, or text payload."""


class UnknownSlotError(AssemblyError):
    """An operation refers to a slot that is not active."""


class IncompleteCallError(AssemblyError):
    """A call is missing required id or name data."""


class ArgumentsError(AssemblyError):
    """A completed call does not contain valid JSON arguments."""


class FragmentField(str, Enum):
    """The three independently streamed parts of a tool call."""

    ID = "id"
    NAME = "name"
    ARGUMENTS = "arguments"


@dataclass(frozen=True, slots=True)
class Fragment:
    """One arbitrary-length piece of a single tool-call field."""

    slot: Hashable
    field: FragmentField | str
    text: str


@dataclass(frozen=True, slots=True)
class ToolCall:
    """A fully assembled tool call."""

    slot: Hashable
    id: str
    name: str
    arguments_text: str
    arguments: Any

    def as_dict(self, *, include_slot: bool = False) -> dict[str, Any]:
        value = {
            "id": self.id,
            "name": self.name,
            "arguments": self.arguments,
        }
        if include_slot:
            value["slot"] = self.slot
        return value


class _CallBuffer:
    __slots__ = ("id", "name", "arguments", "seen_id", "seen_name", "seen_arguments")

    def __init__(self) -> None:
        self.id = StringIO()
        self.name = StringIO()
        self.arguments = StringIO()
        self.seen_id = False
        self.seen_name = False
        self.seen_arguments = False

    def append(self, field: FragmentField, text: str) -> None:
        if field is FragmentField.ID:
            self.id.write(text)
            self.seen_id = True
        elif field is FragmentField.NAME:
            self.name.write(text)
            self.seen_name = True
        else:
            self.arguments.write(text)
            self.seen_arguments = True

    def build(self, slot: Hashable) -> ToolCall:
        if not self.seen_id or not self.seen_name:
            raise IncompleteCallError(
                f"slot {slot!r} is missing its id or name"
            )

        call_id = self.id.getvalue()
        name = self.name.getvalue()
        arguments_text = self.arguments.getvalue()
        if not call_id:
            raise IncompleteCallError(f"slot {slot!r} has an empty id")
        if not name:
            raise IncompleteCallError(f"slot {slot!r} has an empty name")

        try:
            arguments = json.loads(arguments_text) if arguments_text else {}
        except json.JSONDecodeError as exc:
            raise ArgumentsError(
                f"slot {slot!r} has invalid JSON arguments: {exc.msg}"
            ) from exc

        return ToolCall(
            slot=slot,
            id=call_id,
            name=name,
            arguments_text=arguments_text,
            arguments=arguments,
        )


class ToolCallAssembler:
    """Route fragments by ``slot`` and return one object per completed call.

    A slot is an upstream-assigned stream position (for example, an API
    ``index``). It must stay stable for that call and be unique among active
    calls; it may be reused after that call finishes or is discarded. Never
    use a streamed id as the routing key: its characters can arrive partly or
    not at all before other fragments for the same call.
    """

    __slots__ = ("_buffers", "_closed")

    def __init__(self) -> None:
        self._buffers: dict[Hashable, _CallBuffer] = {}
        self._closed = False

    @property
    def closed(self) -> bool:
        return self._closed

    @property
    def active_slots(self) -> tuple[Hashable, ...]:
        return tuple(self._buffers)

    def __len__(self) -> int:
        return len(self._buffers)

    def feed(self, slot: Hashable, field: FragmentField | str, text: str) -> None:
        """Append one fragment. ``text`` may be empty or split at any boundary."""
        self._ensure_open()
        normalized = _normalize_field(field, slot)

        if not isinstance(text, str):
            raise InvalidFragmentError(
                f"slot {slot!r} fragment text must be str, got {type(text).__name__}"
            )
        try:
            hash(slot)
        except TypeError as exc:
            raise InvalidFragmentError("slot must be hashable") from exc

        buffer = self._buffers.get(slot)
        if buffer is None:
            buffer = self._buffers[slot] = _CallBuffer()
        buffer.append(normalized, text)

    def feed_fragment(self, fragment: Fragment) -> None:
        """Append a :class:`Fragment` instance."""
        self.feed(fragment.slot, fragment.field, fragment.text)

    def finish(self, slot: Hashable) -> ToolCall:
        """Validate and return a call, releasing its buffer before returning."""
        self._ensure_open()
        buffer = self._get_buffer(slot)
        call = buffer.build(slot)
        del self._buffers[slot]
        return call

    def finish_all(self) -> tuple[ToolCall, ...]:
        """Finish every active call atomically and release all their buffers."""
        self._ensure_open()
        slots = tuple(self._buffers)
        calls = tuple(self._buffers[slot].build(slot) for slot in slots)
        for slot in slots:
            del self._buffers[slot]
        return calls

    def discard(self, slot: Hashable) -> None:
        """Drop an abandoned active call and release its memory."""
        self._ensure_open()
        self._get_buffer(slot)
        del self._buffers[slot]

    def discard_all(self) -> None:
        """Drop all active calls without producing results."""
        self._ensure_open()
        self._buffers.clear()

    def close(self) -> tuple[ToolCall, ...]:
        """Finish all active calls, then reject further input."""
        self._ensure_open()
        calls = self.finish_all()
        self._closed = True
        return calls

    def abort(self) -> None:
        """Release all active calls, then reject further input."""
        self._buffers.clear()
        self._closed = True

    def __enter__(self) -> ToolCallAssembler:
        self._ensure_open()
        return self

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> bool:
        if exc_type is None:
            self.close()
        else:
            self.abort()
        return False

    def _get_buffer(self, slot: Hashable) -> _CallBuffer:
        try:
            return self._buffers[slot]
        except (KeyError, TypeError) as exc:
            raise UnknownSlotError(f"slot {slot!r} is not active") from exc

    def _ensure_open(self) -> None:
        if self._closed:
            raise AssemblyError("assembler is closed")


def _normalize_field(field: FragmentField | str, slot: Hashable) -> FragmentField:
    if isinstance(field, FragmentField):
        return field
    if isinstance(field, str):
        try:
            return FragmentField(field)
        except ValueError:
            pass
    raise InvalidFragmentError(
        f"slot {slot!r} has unknown field {field!r}; "
        "expected 'id', 'name', or 'arguments'"
    )
