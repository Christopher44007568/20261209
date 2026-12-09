"""Streaming parser for the manifest byte stream.

Manifest bytes arrive in chunks that may split an entry record - including
its UTF-8 file name - at any point.  Only the bytes of the single record
currently being parsed are buffered, so memory does not grow with the
number of entries.
"""

from __future__ import annotations

from . import format as fmt
from .errors import ArcFormatError, ArcNameError


class ManifestStreamer:
    def __init__(self, expected_entries: int) -> None:
        self.expected_entries = expected_entries
        self.entries: list[dict] = []
        self.bytes_consumed = 0
        self._pending = bytearray()
        self._next_id = 0
        self._current: dict | None = None
        self._name_remaining = 0
        self._name_parts: list[bytes] = []

    def feed(self, chunk: bytes) -> list[dict]:
        """Consume one manifest chunk and return any completed entries."""
        self.bytes_consumed += len(chunk)
        self._pending.extend(chunk)
        completed: list[dict] = []
        data = self._pending
        offset = 0

        while offset < len(data):
            if self._current is None:
                if self._next_id >= self.expected_entries:
                    raise ArcFormatError("more manifest records than declared")
                if len(data) - offset < fmt.ENTRY_FIXED_SIZE:
                    break
                name_length, flags, size, entry_crc = fmt.parse_entry_head(
                    data[offset : offset + fmt.ENTRY_FIXED_SIZE]
                )
                offset += fmt.ENTRY_FIXED_SIZE
                self._current = {
                    "id": self._next_id,
                    "name": None,
                    "size": size,
                    "crc": entry_crc,
                    "flags": flags,
                }
                self._name_remaining = name_length
                self._name_parts = []

            available = min(self._name_remaining, len(data) - offset)
            if available:
                self._name_parts.append(bytes(data[offset : offset + available]))
                offset += available
                self._name_remaining -= available
            if self._name_remaining:
                break

            name_bytes = b"".join(self._name_parts)
            try:
                name = name_bytes.decode("utf-8")
            except UnicodeDecodeError as exc:
                raise ArcNameError("entry name is not valid UTF-8") from exc
            if not name or "\x00" in name:
                raise ArcNameError("entry name must be non-empty and NUL-free")
            self._current["name"] = name
            self.entries.append(self._current)
            completed.append(self._current)
            self._current = None
            self._name_parts = []
            self._next_id += 1

        del data[:offset]
        return completed

    def finish(self) -> None:
        if self._current is not None or self._pending:
            raise ArcFormatError("manifest ended in the middle of an entry")
        if self._next_id != self.expected_entries:
            raise ArcFormatError(
                f"manifest declares {self.expected_entries} entries but contains "
                f"{self._next_id}"
            )
