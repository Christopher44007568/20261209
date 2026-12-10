from __future__ import annotations

import ctypes
import os
import tempfile
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator, Sequence
from array import array

from ._native import IDBuffer, NativeLibraryError, SDMemoryStats, load_library


class StringDictionaryError(RuntimeError):
    pass


class UnknownTokenError(KeyError):
    pass


@dataclass(frozen=True, slots=True)
class RecordInfo:
    identifier: int
    text: str
    version: int
    active: bool
    length: int


def _to_utf8(value: str | bytes | bytearray | memoryview) -> bytes:
    if isinstance(value, str):
        return value.encode("utf-8")
    if isinstance(value, (bytes, bytearray, memoryview)):
        return bytes(value)
    raise TypeError("token must be str, bytes, bytearray, or memoryview")


class StringDictionary:
    """Persistent, versioned string-to-uint32 dictionary.

    The public identifier is the immutable content identity. Soft deletion
    records a lifecycle version; re-adding the same bytes reactivates the same
    identifier and increments the version instead of allocating a new ID.
    """

    def __init__(
        self,
        expected_tokens: int = 256,
        *,
        path: str | os.PathLike[str] | None = None,
        library=None,
    ) -> None:
        if expected_tokens < 0:
            raise ValueError("expected_tokens must be non-negative")
        self._lib = library if library is not None else load_library()
        self._lock = threading.RLock()
        self._closed = False
        self.path: Path | None = Path(path) if path is not None else None
        if self.path is not None and self.path.exists():
            self._handle = self._lib.sd_load(os.fsencode(self.path))
            if not self._handle:
                raise StringDictionaryError(f"cannot load dictionary snapshot: {self.path}")
        else:
            self._handle = self._lib.sd_new(int(expected_tokens))
            if not self._handle:
                raise MemoryError("failed to allocate native string dictionary")

    @classmethod
    def load(cls, path: str | os.PathLike[str], *, library=None) -> "StringDictionary":
        dictionary = cls.__new__(cls)
        dictionary._lib = library if library is not None else load_library()
        dictionary._lock = threading.RLock()
        dictionary._closed = False
        dictionary.path = Path(path)
        dictionary._handle = dictionary._lib.sd_load(os.fsencode(dictionary.path))
        if not dictionary._handle:
            raise StringDictionaryError(f"cannot load dictionary snapshot: {dictionary.path}")
        return dictionary

    def close(self) -> None:
        with self._lock:
            if self._handle and not self._closed:
                self._lib.sd_free(self._handle)
            self._handle = None
            self._closed = True

    def __enter__(self) -> "StringDictionary":
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def _require_open(self) -> int:
        if self._closed or not self._handle:
            raise StringDictionaryError("StringDictionary is closed")
        return self._handle

    def add(self, token: str | bytes, *, encoding: str = "utf-8") -> int:
        if isinstance(token, str):
            key = token.encode(encoding)
        else:
            key = _to_utf8(token)
        identifier = ctypes.c_uint32()
        version = ctypes.c_uint32()
        created = ctypes.c_int()
        with self._lock:
            handle = self._require_open()
            rc = self._lib.sd_add_bytes(
                handle, key, len(key), ctypes.byref(identifier),
                ctypes.byref(version), ctypes.byref(created),
            )
        if rc != 0:
            raise StringDictionaryError(f"native add failed with code {rc}")
        return identifier.value

    def encode_one(self, token: str | bytes, *, encoding: str = "utf-8") -> int:
        return self.add(token, encoding=encoding)

    def get_id(
        self, token: str | bytes, *, encoding: str = "utf-8", default: int | None = None
    ) -> int | None:
        if isinstance(token, str):
            key = token.encode(encoding)
        else:
            key = _to_utf8(token)
        identifier = ctypes.c_uint32()
        version = ctypes.c_uint32()
        flags = ctypes.c_uint32()
        with self._lock:
            handle = self._require_open()
            rc = self._lib.sd_lookup_bytes(
                handle, key, len(key), ctypes.byref(identifier),
                ctypes.byref(version), ctypes.byref(flags),
            )
        if rc == 1:
            return default
        if rc != 0:
            raise StringDictionaryError(f"native lookup failed with code {rc}")
        return identifier.value

    def __contains__(self, token: object) -> bool:
        if not isinstance(token, (str, bytes, bytearray, memoryview)):
            return False
        return self.get_id(token) is not None

    def delete(self, token: str | bytes, *, encoding: str = "utf-8") -> bool:
        if isinstance(token, str):
            key = token.encode(encoding)
        else:
            key = _to_utf8(token)
        changed = ctypes.c_int()
        with self._lock:
            handle = self._require_open()
            rc = self._lib.sd_delete_bytes(handle, key, len(key), ctypes.byref(changed))
        if rc == 1:
            return False
        if rc != 0:
            raise StringDictionaryError(f"native delete failed with code {rc}")
        return bool(changed.value)

    remove = delete

    def _record_fields(self, identifier: int):
        data_ptr = ctypes.c_void_p()
        length = ctypes.c_uint32()
        version = ctypes.c_uint32()
        flags = ctypes.c_uint32()
        with self._lock:
            handle = self._require_open()
            rc = self._lib.sd_get_text(
                handle, int(identifier), ctypes.byref(data_ptr),
                ctypes.byref(length), ctypes.byref(version), ctypes.byref(flags),
            )
        if rc != 0:
            raise UnknownTokenError(f"unknown dictionary ID: {identifier}")
        if not data_ptr.value and length.value:
            raise StringDictionaryError("native returned an invalid text pointer")
        raw = ctypes.string_at(data_ptr.value or 0, length.value)
        return raw, length.value, version.value, flags.value

    def decode_bytes(self, identifier: int) -> bytes:
        raw, _, _, _ = self._record_fields(identifier)
        return raw

    def decode(self, identifier: int, *, encoding: str = "utf-8") -> str:
        raw, _, _, _ = self._record_fields(identifier)
        return raw.decode(encoding)

    def decode_many(self, identifiers: Iterable[int], *, encoding: str = "utf-8") -> list[str]:
        return [self.decode(int(identifier), encoding=encoding) for identifier in identifiers]

    def record_info(self, identifier: int, *, encoding: str = "utf-8") -> RecordInfo:
        raw, length, version, flags = self._record_fields(identifier)
        return RecordInfo(
            identifier=int(identifier),
            text=raw.decode(encoding),
            version=version,
            active=bool(flags & 1),
            length=length,
        )

    def __len__(self) -> int:
        with self._lock:
            return int(self._lib.sd_record_count(self._require_open()))

    def active_count(self) -> int:
        return sum(1 for info in self.iter_records() if info.active)

    def iter_records(self, *, encoding: str = "utf-8") -> Iterator[RecordInfo]:
        count = len(self)
        for identifier in range(1, count + 1):
            yield self.record_info(identifier, encoding=encoding)

    def encode_many(self, tokens: Iterable[str | bytes], *, encoding: str = "utf-8") -> list[int]:
        return [self.add(token, encoding=encoding) for token in tokens]

    def encode(self, tokens: str | bytes | Iterable[str | bytes], *, encoding: str = "utf-8"):
        """Encode one token or an iterable of tokens.

        Use :meth:`encode_bytes` for the high-throughput newline-delimited
        byte-stream path used by the 1 GiB/s contract.
        """
        if isinstance(tokens, (str, bytes, bytearray, memoryview)):
            return self.add(tokens, encoding=encoding)
        return self.encode_many(tokens, encoding=encoding)

    def encode_text(
        self,
        text: str,
        *,
        separator: str = "\n",
        create: bool = True,
        keep_empty: bool = False,
    ) -> IDBuffer:
        return self.encode_bytes(
            text.encode("utf-8"),
            separator=separator.encode("ascii"),
            create=create,
            keep_empty=keep_empty,
        )

    def encode_bytes(
        self,
        data: bytes | bytearray | memoryview,
        *,
        separator: bytes | str = b"\n",
        create: bool = True,
        keep_empty: bool = False,
    ) -> IDBuffer:
        if isinstance(separator, str):
            separator_bytes = separator.encode("ascii")
        else:
            separator_bytes = bytes(separator)
        if len(separator_bytes) != 1:
            raise ValueError("separator must be exactly one byte")
        payload = bytes(data)
        with self._lock:
            handle = self._require_open()
            pointer = self._lib.sd_encode_stream_alloc(
                handle,
                payload,
                len(payload),
                separator_bytes[0],
                1 if create else 0,
                1 if keep_empty else 0,
            )
            if not pointer:
                raise StringDictionaryError("native stream encoding failed")
            return IDBuffer(self._lib, pointer)

    def encode_bytes_array(self, data: bytes, **kwargs) -> "array":
        return self.encode_bytes(data, **kwargs).as_array()

    def encode_into(
        self,
        data: bytes | bytearray | memoryview,
        output: "array[int] | ctypes.Array[ctypes.c_uint32]",
        *,
        separator: bytes | str = b"\n",
        create: bool = True,
        keep_empty: bool = False,
        compute_checksum: bool = False,
        workers: int = 1,
    ) -> tuple[int, int | None]:
        """Encode into a caller-owned uint32 array.

        Returns ``(count, checksum)``; checksum is ``None`` unless requested.
        The hot benchmark path leaves checksum computation disabled.
        ``workers > 1`` uses ordered newline-aligned parallel scans on a
        read-only dictionary (``create=False``).
        """
        if workers < 1:
            raise ValueError("workers must be at least 1")
        if isinstance(separator, str):
            separator_bytes = separator.encode("ascii")
        else:
            separator_bytes = bytes(separator)
        if len(separator_bytes) != 1:
            raise ValueError("separator must be exactly one byte")
        payload = bytes(data)
        capacity = len(output)
        if isinstance(output, array):
            output_ptr = output.buffer_info()[0]
        elif isinstance(output, ctypes.Array):
            output_ptr = ctypes.addressof(output)
        else:
            raise TypeError("output must be array('I') or a ctypes uint32 array")
        count = ctypes.c_size_t()
        checksum = ctypes.c_uint64()
        checksum_ptr = ctypes.byref(checksum) if compute_checksum else None
        with self._lock:
            handle = self._require_open()
            if workers == 1:
                rc = self._lib.sd_encode_stream_into(
                    handle, payload, len(payload), separator_bytes[0],
                    1 if create else 0, 1 if keep_empty else 0,
                    output_ptr, capacity, ctypes.byref(count), checksum_ptr,
                )
            else:
                if create:
                    raise ValueError("parallel encode_into requires create=False")
                if compute_checksum:
                    raise ValueError("parallel encode_into does not compute checksums")
                rc = self._lib.sd_encode_stream_parallel(
                    handle, payload, len(payload), separator_bytes[0],
                    1 if keep_empty else 0, output_ptr, capacity,
                    ctypes.byref(count), ctypes.c_uint32(workers),
                )
        if rc == -5:
            raise ValueError(f"output capacity {capacity} is smaller than token count {count.value}")
        if rc == 2:
            raise UnknownTokenError("stream contains an unknown token with create=False")
        if rc != 0:
            raise StringDictionaryError(f"native encode-into failed with code {rc}")
        return count.value, checksum.value if compute_checksum else None

    def save(self, path: str | os.PathLike[str] | None = None) -> Path:
        target = Path(path) if path is not None else self.path
        if target is None:
            raise ValueError("save requires a path or a dictionary path")
        target.parent.mkdir(parents=True, exist_ok=True)
        descriptor, temporary_name = tempfile.mkstemp(
            prefix=f".{target.name}.", suffix=".tmp", dir=target.parent
        )
        os.close(descriptor)
        temporary = Path(temporary_name)
        try:
            with self._lock:
                handle = self._require_open()
                rc = self._lib.sd_save(handle, os.fsencode(temporary))
            if rc != 0:
                raise StringDictionaryError(f"native save failed with code {rc}")
            os.replace(temporary, target)
            directory_fd = os.open(target.parent, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
        self.path = target
        return target

    def memory_stats(self) -> dict[str, int]:
        stats = SDMemoryStats()
        with self._lock:
            handle = self._require_open()
            rc = self._lib.sd_memory_stats(handle, ctypes.byref(stats))
        if rc != 0:
            raise StringDictionaryError(f"memory stats failed with code {rc}")
        return {
            "table_bytes": int(stats.table_bytes),
            "record_bytes": int(stats.record_bytes),
            "pool_capacity_bytes": int(stats.pool_capacity_bytes),
            "dictionary_allocated_bytes": int(stats.dictionary_bytes),
            "table_capacity": int(stats.table_capacity),
            "record_count": int(stats.record_count),
            "record_capacity": int(stats.record_capacity),
            "pool_used_bytes": int(stats.pool_used),
            "pool_capacity": int(stats.pool_capacity),
        }

    def memory_ratio(self, original_bytes: int) -> float:
        if original_bytes <= 0:
            raise ValueError("original_bytes must be positive")
        return self.memory_stats()["dictionary_allocated_bytes"] / original_bytes
