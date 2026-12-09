"""Bounded-memory GraphQL incremental response parser and merge engine."""

from __future__ import annotations

import copy
import hashlib
import json
from collections import OrderedDict
from collections.abc import Iterable, Iterator
from typing import Any

from .errors import (
    IncompleteResponse,
    IncrementalError,
    InvalidJSONPayload,
    InvalidPath,
    InvalidPayloadShape,
    MissingIncrementalPatch,
    StateError,
)
from .model import (
    IncrementalResponse,
    PatchKey,
    PatchRecord,
    PathSegment,
    PendingPatch,
)
from .multipart import MultipartDecoder, MultipartPart

_UNSET = object()
_DEFAULT_DUPLICATE_WINDOW = 1024


def _reject_json_constant(value: str) -> Any:
    raise ValueError(f"non-finite JSON number is not allowed: {value}")


def _decode_json(body: bytes) -> dict[str, Any]:
    try:
        text = body.decode("utf-8")
        if text.startswith("\ufeff"):
            text = text[1:]
        value = json.loads(text, parse_constant=_reject_json_constant)
    except (UnicodeDecodeError, ValueError, json.JSONDecodeError) as exc:
        raise InvalidJSONPayload(f"invalid JSON payload: {exc}") from exc
    if not isinstance(value, dict):
        raise InvalidPayloadShape("each multipart body must be a JSON object")
    return value


def _path(value: Any, *, field: str = "path") -> tuple[PathSegment, ...]:
    if value is None:
        return ()
    if not isinstance(value, (list, tuple)):
        raise InvalidPath(f"{field} must be an array")
    result: list[PathSegment] = []
    for segment in value:
        if isinstance(segment, bool) or not isinstance(segment, (str, int)):
            raise InvalidPath(f"{field} segment must be a string or integer")
        if isinstance(segment, int) and segment < 0:
            raise InvalidPath(f"{field} list index cannot be negative")
        result.append(segment)
    return tuple(result)


def _clone(value: Any) -> Any:
    return copy.deepcopy(value)


class IncrementalParser:
    """Merge GraphQL multipart incremental payloads without retaining chunks.

    The parser accepts either raw multipart bytes through :meth:`feed` or
    already-decoded payload dictionaries through :meth:`feed_payload`.
    Payloads may arrive before their logical predecessor; fields are merged by
    path and the newest write wins.  ``hasNext: false`` only marks the response
    complete after every declared v0.2 pending patch has received data and a
    completion record (or a patch-level error).
    """

    __slots__ = (
        "_multipart",
        "_wire_used",
        "_data",
        "_errors",
        "_extensions",
        "_versions",
        "_initial_seen",
        "_terminal_seen",
        "_has_next",
        "_payload_count",
        "_patch_count",
        "_next_sequence",
        "_pending",
        "_pending_completed",
        "_pending_data",
        "_pending_errors",
        "_unknown_completed",
        "_unknown_completed_errors",
        "_labels",
        "_paths",
        "_label_path_keys",
        "_defer_keys",
        "_fingerprints",
        "_duplicate_window",
        "_duplicate_count",
        "_expected_keys",
        "_expected_labels",
        "_delivered_keys",
        "_delivered_labels",
        "_keep_history",
        "_history",
        "_finished",
        "_failed",
    )

    def __init__(
        self,
        *,
        content_type: str | None = None,
        boundary: bytes | str | None = None,
        expected_patches: Iterable[PatchKey | str] | None = None,
        keep_patch_history: bool = False,
        duplicate_window: int = _DEFAULT_DUPLICATE_WINDOW,
        max_header_bytes: int = 64 * 1024,
        max_part_bytes: int = 64 * 1024 * 1024,
    ) -> None:
        self._multipart: MultipartDecoder | None = None
        if content_type is not None or boundary is not None:
            self._multipart = MultipartDecoder(
                boundary=boundary,
                content_type=content_type,
                max_header_bytes=max_header_bytes,
                max_part_bytes=max_part_bytes,
            )
        if not isinstance(duplicate_window, int) or isinstance(
            duplicate_window, bool
        ):
            raise TypeError("duplicate_window must be an integer")
        if duplicate_window < 1:
            raise ValueError("duplicate_window must be positive")

        self._wire_used = False
        self._data: Any = _UNSET
        self._errors: list[Any] = []
        self._extensions: dict[str, Any] | None = None
        self._versions: dict[tuple[PathSegment, ...], int] = {}
        self._initial_seen = False
        self._terminal_seen = False
        self._has_next: bool | None = None
        self._payload_count = 0
        self._patch_count = 0
        self._next_sequence = 0
        self._pending: dict[str, PendingPatch] = {}
        self._pending_completed: set[str] = set()
        self._pending_data: set[str] = set()
        self._pending_errors: set[str] = set()
        self._unknown_completed: list[str] = []
        self._unknown_completed_errors: dict[str, tuple[Any, ...]] = {}
        self._labels: dict[str, list[tuple[PathSegment, ...]]] = {}
        self._paths: set[tuple[PathSegment, ...]] = set()
        self._label_path_keys: set[PatchKey] = set()
        self._defer_keys: set[PatchKey] = set()
        self._fingerprints: OrderedDict[bytes, None] = OrderedDict()
        self._duplicate_window = duplicate_window
        self._duplicate_count = 0
        self._expected_keys: set[PatchKey] = set()
        self._expected_labels: set[str] = set()
        self._load_expected(expected_patches)
        self._delivered_keys: set[PatchKey] = set()
        self._delivered_labels: set[str] = set()
        self._keep_history = keep_patch_history
        self._history: list[PatchRecord] = []
        self._finished = False
        self._failed = False

    @property
    def data(self) -> Any:
        """The currently merged data value (``None`` before the first payload)."""
        return None if self._data is _UNSET else self._data

    @property
    def errors(self) -> list[Any]:
        return list(self._errors)

    @property
    def complete(self) -> bool:
        """Whether all declared patches are resolved and hasNext is false."""
        return self._is_complete()

    @property
    def pending_ids(self) -> tuple[int | str, ...]:
        return tuple(
            pending.id
            for key, pending in self._pending.items()
            if key not in self._pending_completed
        )

    @property
    def duplicate_count(self) -> int:
        return self._duplicate_count

    @property
    def payload_count(self) -> int:
        return self._payload_count

    @property
    def patch_count(self) -> int:
        return self._patch_count

    @property
    def labels(self) -> dict[str, tuple[tuple[PathSegment, ...], ...]]:
        return {
            label: tuple(paths) for label, paths in self._labels.items()
        }

    def feed(
        self, chunk: bytes | bytearray | memoryview
    ) -> list[PatchRecord]:
        """Consume raw multipart bytes and return newly applied patches."""
        self._require_accepting()
        if self._multipart is None:
            raise StateError(
                "raw multipart input requires content_type= or boundary="
            )
        self._wire_used = True
        try:
            parts = self._multipart.feed(chunk)
            return self._consume_parts(parts)
        except IncrementalError:
            self._failed = True
            raise

    def feed_payload(self, payload: dict[str, Any]) -> list[PatchRecord]:
        """Consume one already-decoded JSON payload."""
        self._require_accepting()
        if not isinstance(payload, dict):
            raise TypeError("payload must be a dict")
        try:
            return self._process_payload(payload)
        except IncrementalError:
            self._failed = True
            raise

    def feed_parts(
        self, parts: Iterable[MultipartPart]
    ) -> list[PatchRecord]:
        """Consume already-framed multipart parts."""
        self._require_accepting()
        try:
            return self._consume_parts(parts)
        except IncrementalError:
            self._failed = True
            raise

    def finish(self) -> IncrementalResponse:
        """Finish transport and publish the final response.

        Raises :class:`MissingIncrementalPatch` or
        :class:`IncompleteResponse` rather than returning a falsely complete
        response.
        """
        self._require_accepting()
        if self._multipart is not None and self._wire_used:
            try:
                parts = self._multipart.finish()
            except IncrementalError:
                self._failed = True
                raise
            try:
                self._consume_parts(parts)
            except IncrementalError:
                self._failed = True
                raise
        result = self._build_response(clone_data=False)
        if not result.complete:
            missing_pending = self._missing_pending_keys()
            if missing_pending:
                raise MissingIncrementalPatch(
                    missing_pending, self._delivered_keys
                )
            if self.pending_ids:
                raise IncompleteResponse(
                    "incremental response has unresolved patch ids: "
                    + repr(self.pending_ids)
                )
            missing_keys, missing_labels = self._missing_expected()
            if missing_keys or missing_labels:
                raise MissingIncrementalPatch(
                    tuple(missing_keys) + tuple(missing_labels),
                    self._delivered_keys,
                )
            if self._unknown_completed:
                raise IncompleteResponse(
                    "completion ids were never declared as pending: "
                    + repr(tuple(self._unknown_completed))
                )
            raise IncompleteResponse(
                "response ended without hasNext: false"
            )
        self._finished = True
        return result

    def snapshot(self) -> IncrementalResponse:
        """Return current merged data; ``complete`` is never guessed."""
        return self._build_response()

    def iter_multipart(
        self, chunks: Iterable[bytes | bytearray | memoryview]
    ) -> Iterator[PatchRecord]:
        """Yield patches while consuming an iterable of wire chunks."""
        for chunk in chunks:
            yield from self.feed(chunk)

    def _require_accepting(self) -> None:
        if self._failed:
            raise StateError("parser cannot continue after a previous error")
        if self._finished:
            raise StateError("parser is already finished")

    def _consume_parts(self, parts: Iterable[MultipartPart]) -> list[PatchRecord]:
        records: list[PatchRecord] = []
        for part in parts:
            records.extend(self._process_payload(_decode_json(part.body)))
        return records

    def _load_expected(
        self, expected: Iterable[PatchKey | str] | None
    ) -> None:
        if expected is None:
            return
        for item in expected:
            if isinstance(item, str):
                self._expected_labels.add(item)
                continue
            if (
                not isinstance(item, tuple)
                or len(item) != 2
                or not isinstance(item[1], tuple)
            ):
                raise TypeError(
                    "expected_patches entries must be labels or (label, path)"
                )
            label, path = item
            if label is not None and not isinstance(label, str):
                raise TypeError("expected_patches label must be a string or None")
            self._expected_keys.add((label, _path(list(path))))

    def _process_payload(self, payload: dict[str, Any]) -> list[PatchRecord]:
        self._payload_count += 1
        records: list[PatchRecord] = []

        has_next = payload.get("hasNext", _UNSET)
        if has_next is not _UNSET:
            if not isinstance(has_next, bool):
                raise InvalidPayloadShape("hasNext must be a boolean")
            if has_next:
                if not self._terminal_seen:
                    self._has_next = True
            else:
                self._terminal_seen = True
                self._has_next = False

        if "errors" in payload:
            self._merge_errors(payload["errors"])
        if "extensions" in payload:
            self._merge_extensions(payload["extensions"])

        if not self._initial_seen:
            self._initial_seen = True
            if "data" in payload:
                self._data = _clone(payload["data"])
            else:
                self._data = None
        elif "data" in payload:
            sequence = self._allocate_sequence()
            self._merge_at((), payload["data"], sequence)

        if "pending" in payload:
            self._register_pending(payload["pending"])
        if "incremental" in payload:
            records.extend(self._process_incremental(payload["incremental"]))
        if "completed" in payload:
            records.extend(self._process_completed(payload["completed"]))

        return records

    def _register_pending(self, value: Any) -> None:
        if value is None:
            return
        if not isinstance(value, list):
            raise InvalidPayloadShape("pending must be an array")
        for descriptor in value:
            if not isinstance(descriptor, dict):
                raise InvalidPayloadShape("pending entries must be objects")
            if "id" not in descriptor:
                raise InvalidPayloadShape("pending entry is missing id")
            patch_id = descriptor["id"]
            key = self._id_key(patch_id)
            path = _path(descriptor.get("path"))
            label = descriptor.get("label")
            if label is not None and not isinstance(label, str):
                raise InvalidPayloadShape("patch label must be a string")
            existing = self._pending.get(key)
            if existing is not None:
                if existing.path != path or existing.label != label:
                    raise InvalidPayloadShape(
                        f"pending id {patch_id!r} was declared with conflicting metadata"
                    )
                continue
            self._pending[key] = PendingPatch(
                id=patch_id,
                path=path,
                label=label,
                sequence=self._allocate_sequence(),
            )
            if key in self._unknown_completed:
                self._unknown_completed.remove(key)
                self._pending_completed.add(key)
                if key in self._unknown_completed_errors:
                    self._pending_errors.add(key)
                    del self._unknown_completed_errors[key]

    def _process_incremental(self, value: Any) -> list[PatchRecord]:
        if value is None:
            return []
        if not isinstance(value, list):
            raise InvalidPayloadShape("incremental must be an array")
        records: list[PatchRecord] = []
        for entry in value:
            if not isinstance(entry, dict):
                raise InvalidPayloadShape("incremental entries must be objects")
            nested = entry.get("incremental", _UNSET)
            record = self._process_patch(entry)
            if record is not None:
                records.append(record)
            if nested is not _UNSET:
                records.extend(self._process_incremental(nested))
        return records

    def _process_patch(self, entry: dict[str, Any]) -> PatchRecord | None:
        patch_id = entry.get("id", _UNSET)
        pending: PendingPatch | None = None
        if patch_id is not _UNSET:
            key = self._id_key(patch_id)
            pending = self._pending.get(key)
            if pending is None:
                if "path" not in entry:
                    raise InvalidPayloadShape(
                        f"incremental entry references unknown pending id {patch_id!r}"
                    )

        sub_path = _path(entry.get("subPath"), field="subPath")
        if pending is not None:
            path = pending.path + sub_path
        else:
            path = _path(entry.get("path")) + sub_path
        label = entry.get("label", pending.label if pending is not None else None)
        if label is not None and not isinstance(label, str):
            raise InvalidPayloadShape("patch label must be a string")

        has_data = "data" in entry
        has_items = "items" in entry
        if has_data and has_items:
            raise InvalidPayloadShape(
                "an incremental entry cannot contain both data and items"
            )
        if not has_data and not has_items:
            errors = self._read_errors(entry.get("errors"))
            if not errors and "incremental" not in entry:
                return None
            return self._failed_record(
                entry, path, label, pending, errors, sub_path
            )

        errors = self._read_errors(entry.get("errors"))
        kind = "stream" if has_items else "defer"
        data = entry.get("data") if has_data else _UNSET
        items_value = entry.get("items") if has_items else _UNSET
        if has_items and not isinstance(items_value, list):
            raise InvalidPayloadShape("stream items must be an array")

        fingerprint_id = (
            None if kind == "stream" else (
                patch_id if patch_id is not _UNSET else None
            )
        )
        digest = self._fingerprint(
            fingerprint_id,
            path,
            label,
            kind,
            data,
            tuple(items_value) if has_items else None,
            sub_path,
        )
        duplicate = self._fingerprint_seen(digest)
        if (
            kind == "defer"
            and label is not None
            and (label, path) in self._defer_keys
        ):
            duplicate = True
        self._remember_fingerprint(digest)

        if pending is not None:
            self._pending_data.add(self._id_key(pending.id))

        if duplicate:
            self._duplicate_count += 1
            self._record_key(label, path)
            return PatchRecord(
                path=path,
                label=label,
                id=pending.id if pending is not None else (
                    None if patch_id is _UNSET else patch_id
                ),
                kind=kind,
                sequence=0,
                errors=errors,
                status="duplicate",
                sub_path=sub_path,
            )

        sequence = (
            pending.sequence
            if pending is not None
            else self._allocate_sequence()
        )
        if kind == "defer":
            if label is not None:
                self._defer_keys.add((label, path))
            self._merge_at(path, data, sequence)
        else:
            self._append_stream(path, items_value, sequence)
        if errors:
            self._errors.extend(_clone(errors))
        self._record_path(path)
        if label is not None:
            self._record_key(label, path)
        self._delivered_keys.add((label, path))

        status = "failed" if errors else "applied"
        record = PatchRecord(
            path=path,
            label=label,
            id=pending.id if pending is not None else (
                None if patch_id is _UNSET else patch_id
            ),
            kind=kind,
            sequence=sequence,
            data=_clone(data) if has_data else None,
            items=tuple(_clone(items_value)) if has_items else None,
            errors=errors,
            status=status,
            sub_path=sub_path,
        )
        self._patch_count += 1
        if self._keep_history:
            self._history.append(record)
        return record

    def _failed_record(
        self,
        entry: dict[str, Any],
        path: tuple[PathSegment, ...],
        label: str | None,
        pending: PendingPatch | None,
        errors: tuple[Any, ...],
        sub_path: tuple[PathSegment, ...],
    ) -> PatchRecord:
        patch_id = entry.get("id", _UNSET)
        if pending is not None:
            self._pending_errors.add(self._id_key(pending.id))
        self._record_path(path)
        if errors:
            self._errors.extend(_clone(errors))
        if label is not None:
            self._record_key(label, path)
        self._patch_count += 1
        record = PatchRecord(
            path=path,
            label=label,
            id=None if patch_id is _UNSET else patch_id,
            kind="defer",
            errors=errors,
            status="failed",
            sub_path=sub_path,
        )
        if self._keep_history:
            self._history.append(record)
        return record

    def _process_completed(self, value: Any) -> list[PatchRecord]:
        if value is None:
            return []
        if not isinstance(value, list):
            raise InvalidPayloadShape("completed must be an array")
        records: list[PatchRecord] = []
        for entry in value:
            if not isinstance(entry, dict):
                raise InvalidPayloadShape("completed entries must be objects")
            if "id" not in entry:
                raise InvalidPayloadShape("completed entry is missing id")
            key = self._id_key(entry["id"])
            errors = self._read_errors(entry.get("errors"))
            pending = self._pending.get(key)
            if pending is None:
                if key in self._unknown_completed:
                    continue
                self._unknown_completed.append(key)
                if errors:
                    self._unknown_completed_errors[key] = errors
                    self._errors.extend(_clone(errors))
                    path = _path(entry.get("path"))
                    label = entry.get("label")
                    if label is not None and not isinstance(label, str):
                        raise InvalidPayloadShape("patch label must be a string")
                    self._record_path(path)
                    records.append(
                        PatchRecord(
                            path=path,
                            label=label,
                            id=entry["id"],
                            errors=errors,
                            status="failed",
                        )
                    )
                continue
            already_completed = key in self._pending_completed
            self._pending_completed.add(key)
            if already_completed:
                if "data" in entry or "items" in entry:
                    record = self._process_patch(dict(entry))
                    if record is not None:
                        records.append(record)
                continue
            if errors:
                self._pending_errors.add(key)
            if "data" in entry or "items" in entry:
                record = self._process_patch(dict(entry))
                if record is not None:
                    records.append(record)
            elif errors:
                self._errors.extend(_clone(errors))
                self._record_path(pending.path)
                records.append(
                    PatchRecord(
                        path=pending.path,
                        label=pending.label,
                        id=pending.id,
                        errors=errors,
                        status="failed",
                    )
                )
        return records

    def _allocate_sequence(self) -> int:
        self._next_sequence += 1
        return self._next_sequence

    @staticmethod
    def _id_key(patch_id: int | str) -> str:
        if isinstance(patch_id, bool) or not isinstance(patch_id, (int, str)):
            raise InvalidPayloadShape("patch id must be an integer or string")
        return str(patch_id)

    @staticmethod
    def _read_errors(value: Any) -> tuple[Any, ...]:
        if value is None:
            return ()
        if not isinstance(value, list):
            raise InvalidPayloadShape("errors must be an array")
        return tuple(_clone(value))

    def _merge_errors(self, value: Any) -> None:
        if value is None:
            return
        if not isinstance(value, list):
            raise InvalidPayloadShape("errors must be an array")
        self._errors.extend(_clone(value))

    def _merge_extensions(self, value: Any) -> None:
        if value is None:
            return
        if not isinstance(value, dict):
            raise InvalidPayloadShape("extensions must be an object")
        if self._extensions is None:
            self._extensions = _clone(value)
        else:
            self._deep_update(self._extensions, value)

    @classmethod
    def _deep_update(cls, target: dict[str, Any], source: dict[str, Any]) -> None:
        for key, value in source.items():
            current = target.get(key)
            if isinstance(current, dict) and isinstance(value, dict):
                cls._deep_update(current, value)
            else:
                target[key] = _clone(value)

    def _record_key(
        self, label: str | None, path: tuple[PathSegment, ...]
    ) -> None:
        self._record_path(path)
        if label is None:
            return
        key = (label, path)
        self._delivered_labels.add(label)
        self._delivered_keys.add(key)
        if key in self._label_path_keys:
            return
        self._label_path_keys.add(key)
        self._labels.setdefault(label, []).append(path)

    def _record_path(self, path: tuple[PathSegment, ...]) -> None:
        self._paths.add(path)

    @staticmethod
    def _fingerprint(
        patch_id: Any,
        path: tuple[PathSegment, ...],
        label: str | None,
        kind: str,
        data: Any,
        items: tuple[Any, ...] | None,
        sub_path: tuple[PathSegment, ...],
    ) -> bytes:
        payload = {
            "id": None if patch_id is _UNSET else patch_id,
            "path": path,
            "label": label,
            "kind": kind,
            "data": None if data is _UNSET else data,
            "items": items,
            "subPath": sub_path,
        }
        canonical = json.dumps(
            payload,
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8")
        return hashlib.blake2b(canonical, digest_size=16).digest()

    def _fingerprint_seen(self, digest: bytes) -> bool:
        return digest in self._fingerprints

    def _remember_fingerprint(self, digest: bytes) -> None:
        self._fingerprints[digest] = None
        self._fingerprints.move_to_end(digest)
        while len(self._fingerprints) > self._duplicate_window:
            self._fingerprints.popitem(last=False)

    def _merge_at(
        self, path: tuple[PathSegment, ...], value: Any, sequence: int
    ) -> None:
        if not path:
            self._merge_root(value, sequence)
            return
        location = self._prepare_parent(path, sequence)
        if location is None:
            return
        parent, key = location
        self._merge_value(path, parent, key, value, sequence)

    def _merge_root(self, value: Any, sequence: int) -> None:
        if isinstance(value, dict) and isinstance(self._data, dict):
            for key, child in value.items():
                child_path = (key,)
                self._merge_value(
                    child_path, self._data, key, child, sequence
                )
            return
        if sequence > self._versions.get((), -1):
            self._data = _clone(value)
            self._versions[()] = sequence

    def _prepare_parent(
        self, path: tuple[PathSegment, ...], sequence: int
    ) -> tuple[Any, PathSegment] | None:
        if not isinstance(self._data, (dict, list)):
            if sequence <= self._versions.get((), -1):
                return None
            self._data = {} if isinstance(path[0], str) else []
            self._versions[()] = sequence

        current: Any = self._data
        current_path: tuple[PathSegment, ...] = ()
        for segment in path[:-1]:
            child_path = current_path + (segment,)
            if isinstance(current, dict):
                if not isinstance(segment, str):
                    raise InvalidPath("string keys are required in object paths")
                child = current.get(segment, _UNSET)
                if child is _UNSET or child is None:
                    child = {} if _container_kind(path, child_path) == "dict" else []
                    current[segment] = child
                    self._versions[child_path] = sequence
                elif not isinstance(child, (dict, list)):
                    if sequence <= self._versions.get(child_path, -1):
                        return None
                    child = {} if _container_kind(path, child_path) == "dict" else []
                    current[segment] = child
                    self._versions[child_path] = sequence
                current = child
            elif isinstance(current, list):
                if not isinstance(segment, int):
                    raise InvalidPath("integer indices are required in list paths")
                while len(current) <= segment:
                    current.append(None)
                child = current[segment]
                if child is None:
                    child = {} if _container_kind(path, child_path) == "dict" else []
                    current[segment] = child
                    self._versions[child_path] = sequence
                elif not isinstance(child, (dict, list)):
                    if sequence <= self._versions.get(child_path, -1):
                        return None
                    child = {} if _container_kind(path, child_path) == "dict" else []
                    current[segment] = child
                    self._versions[child_path] = sequence
                current = child
            else:
                return None
            current_path = child_path
        return current, path[-1]

    def _merge_value(
        self,
        path: tuple[PathSegment, ...],
        parent: Any,
        key: PathSegment,
        incoming: Any,
        sequence: int,
    ) -> None:
        if isinstance(parent, dict):
            if not isinstance(key, str):
                raise InvalidPath("string keys are required in object paths")
            existing = parent.get(key, _UNSET)
            setter = lambda value: parent.__setitem__(key, value)
        elif isinstance(parent, list):
            if not isinstance(key, int):
                raise InvalidPath("integer indices are required in list paths")
            while len(parent) <= key:
                parent.append(None)
            existing = parent[key]
            setter = lambda value: parent.__setitem__(key, value)
        else:
            return

        if isinstance(incoming, dict):
            if not isinstance(existing, dict):
                if sequence <= self._versions.get(path, -1):
                    return
                existing = {}
                setter(existing)
                self._versions[path] = sequence
            for child_key, child_value in incoming.items():
                self._merge_value(
                    path + (child_key,),
                    existing,
                    child_key,
                    child_value,
                    sequence,
                )
            return

        if sequence > self._versions.get(path, -1):
            setter(_clone(incoming))
            self._versions[path] = sequence

    def _append_stream(
        self,
        path: tuple[PathSegment, ...],
        items: list[Any],
        sequence: int,
    ) -> None:
        if path:
            location = self._prepare_parent(path, sequence)
            if location is None:
                return
            parent, key = location
            if isinstance(parent, dict):
                if not isinstance(key, str):
                    raise InvalidPath("string keys are required in object paths")
                target = parent.get(key, _UNSET)
                if not isinstance(target, list):
                    if target is not _UNSET and sequence <= self._versions.get(
                        path, -1
                    ):
                        return
                    target = []
                    parent[key] = target
                    self._versions[path] = sequence
            elif isinstance(parent, list):
                if not isinstance(key, int):
                    raise InvalidPath("integer indices are required in list paths")
                while len(parent) <= key:
                    parent.append(None)
                target = parent[key]
                if not isinstance(target, list):
                    if target is not None and sequence <= self._versions.get(
                        path, -1
                    ):
                        return
                    target = []
                    parent[key] = target
                    self._versions[path] = sequence
            else:
                return
        else:
            if not isinstance(self._data, list):
                if sequence <= self._versions.get((), -1):
                    return
                self._data = []
                self._versions[()] = sequence
            target = self._data

        target.extend(_clone(items))
        self._versions[path] = max(sequence, self._versions.get(path, -1))

    def _missing_pending_keys(self) -> list[PatchKey]:
        missing: list[PatchKey] = []
        for key, pending in self._pending.items():
            if key not in self._pending_completed:
                continue
            if key in self._pending_data or key in self._pending_errors:
                continue
            missing.append((pending.label, pending.path))
        return missing

    def _missing_expected(self) -> tuple[set[PatchKey], set[str]]:
        missing_keys = {
            key
            for key in self._expected_keys
            if key not in self._delivered_keys
        }
        missing_labels = self._expected_labels - self._delivered_labels
        return missing_keys, missing_labels

    def _is_complete(self) -> bool:
        if not self._initial_seen:
            return False
        if (
            self._wire_used
            and self._multipart is not None
            and not self._multipart.closed
        ):
            return False
        terminal = self._terminal_seen or (
            self._has_next is None and self._payload_count == 1
        )
        if not terminal or self._has_next is True:
            return False
        if self._unknown_completed:
            return False
        for key, pending in self._pending.items():
            if key not in self._pending_completed:
                return False
            if key not in self._pending_data and key not in self._pending_errors:
                return False
        missing_keys, missing_labels = self._missing_expected()
        return not missing_keys and not missing_labels

    def _build_response(self, *, clone_data: bool = True) -> IncrementalResponse:
        unresolved = list(self.pending_ids)
        for key in self._unknown_completed:
            if key not in unresolved:
                unresolved.append(key)
        return IncrementalResponse(
            data=(
                None
                if self._data is _UNSET
                else (_clone(self._data) if clone_data else self._data)
            ),
            errors=_clone(self._errors),
            extensions=None if self._extensions is None else _clone(self._extensions),
            complete=self._is_complete(),
            has_next=self._has_next,
            payload_count=self._payload_count,
            patch_count=self._patch_count,
            labels=self.labels,
            paths=tuple(sorted(self._paths, key=repr)),
            unresolved=tuple(unresolved),
            patches=tuple(self._history) if self._keep_history else (),
        )


def _container_kind(
    full_path: tuple[PathSegment, ...], current_path: tuple[PathSegment, ...]
) -> str:
    next_index = len(current_path)
    next_segment = full_path[next_index]
    return "dict" if isinstance(next_segment, str) else "list"
