"""Data classes exposed by the incremental response parser."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

PathSegment = str | int
PatchKey = tuple[str | None, tuple[PathSegment, ...]]


@dataclass(frozen=True, slots=True)
class PatchRecord:
    """One applied incremental patch (or a resolved failure)."""

    path: tuple[PathSegment, ...]
    label: str | None = None
    id: int | str | None = None
    kind: str = "defer"
    sequence: int = 0
    data: Any = None
    items: tuple[Any, ...] | None = None
    errors: tuple[Any, ...] = ()
    status: str = "applied"
    sub_path: tuple[PathSegment, ...] = ()

    @property
    def key(self) -> PatchKey:
        return (self.label, self.path)


@dataclass(frozen=True, slots=True)
class PendingPatch:
    """A v0.2 pending descriptor."""

    id: int | str
    path: tuple[PathSegment, ...]
    label: str | None = None
    sequence: int = 0


@dataclass(slots=True)
class IncrementalResponse:
    """Final or partial merged response."""

    data: Any
    errors: list[Any]
    extensions: dict[str, Any] | None
    complete: bool
    has_next: bool | None
    payload_count: int
    patch_count: int
    labels: dict[str, tuple[tuple[PathSegment, ...], ...]] = field(
        default_factory=dict
    )
    paths: tuple[tuple[PathSegment, ...], ...] = ()
    unresolved: tuple[int | str, ...] = ()
    patches: tuple[PatchRecord, ...] = ()
