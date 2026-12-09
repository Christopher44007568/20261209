"""Public Python API for batched rolling hashes computed in Rust."""

from __future__ import annotations

import ctypes
from array import array
from collections.abc import Iterable

from ._native import (
    checked_u64_array,
    check_status,
    data_pointer,
    load_library,
    u64_pointer,
)

DEFAULT_SEED = 0x524F4C4C53554D31
U64_MAX = 0xFFFFFFFFFFFFFFFF


def _seed(value: int) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError("seed must be an integer")
    if value < 0 or value > U64_MAX:
        raise ValueError("seed must fit in an unsigned 64-bit integer")
    return value


def _chunks(values: Iterable[object]) -> list[object]:
    if isinstance(values, (bytes, bytearray, memoryview)):
        raise TypeError("chunks must be an iterable of separate bytes-like objects")
    return list(values)


class RollingHash:
    """Stateful 64-bit Gear rolling hash.

    ``update`` consumes one batch of bytes. State is carried across calls, so
    concatenating the return values for arbitrary chunk boundaries is identical
    to hashing the concatenated byte stream in one call.
    """

    __slots__ = ("_handle", "_seed")

    def __init__(self, seed: int = DEFAULT_SEED) -> None:
        self._seed = _seed(seed)
        handle = ctypes.c_void_p()
        status = load_library().rollsum_create(self._seed, ctypes.byref(handle))
        check_status(status)
        self._handle = handle

    def _require_open(self) -> ctypes.c_void_p:
        if self._handle is None or not self._handle.value:
            raise ValueError("rolling hash has been closed")
        return self._handle

    @property
    def seed(self) -> int:
        return self._seed

    @property
    def length(self) -> int:
        value = ctypes.c_uint64()
        status = load_library().rollsum_len(self._require_open(), ctypes.byref(value))
        check_status(status)
        return value.value

    def digest(self) -> int:
        value = ctypes.c_uint64()
        status = load_library().rollsum_digest(self._require_open(), ctypes.byref(value))
        check_status(status)
        return value.value

    def reset(self) -> None:
        check_status(load_library().rollsum_reset(self._require_open()))

    def update(self, data: object, *, emit: bool = True) -> array | int:
        """Consume ``data`` in one Rust call.

        With ``emit=True`` return one unsigned 64-bit hash per input byte.
        With ``emit=False`` skip materializing per-byte values and return the
        state digest after the batch.
        """
        pointer, keepalive, length = data_pointer(data)
        if emit:
            out = checked_u64_array(length)
            if length:
                status = load_library().rollsum_update(
                    self._require_open(),
                    pointer,
                    length,
                    ctypes.cast(u64_pointer(out), ctypes.c_void_p),
                    length,
                )
                check_status(status)
            return out

        status = load_library().rollsum_update(
            self._require_open(), pointer, length, None, 0
        )
        check_status(status)
        return self.digest()

    def update_chunks(self, chunks: Iterable[object]) -> array:
        """Consume many chunks in one Rust call and return one digest per chunk."""
        items = _chunks(chunks)
        if not items:
            return checked_u64_array(0)

        pointers = (ctypes.c_void_p * len(items))()
        lengths = (ctypes.c_size_t * len(items))()
        keepalive = []
        for index, item in enumerate(items):
            pointer, alive, length = data_pointer(item)
            pointers[index] = pointer
            lengths[index] = length
            keepalive.append(alive)

        out = checked_u64_array(len(items))
        status = load_library().rollsum_update_many(
            self._require_open(),
            pointers,
            lengths,
            len(items),
            u64_pointer(out),
        )
        check_status(status)
        return out

    def close(self) -> None:
        handle = getattr(self, "_handle", None)
        if handle is not None and handle.value:
            load_library().rollsum_free(handle)
        self._handle = None

    def __enter__(self) -> RollingHash:
        self._require_open()
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def __repr__(self) -> str:
        if self._handle is None or not self._handle.value:
            return "RollingHash(closed)"
        return f"RollingHash(seed={self._seed:#x}, length={self.length})"


def rolling_hash(data: object, seed: int = DEFAULT_SEED) -> array:
    """Return one rolling hash per byte for a fresh scan."""
    seed = _seed(seed)
    pointer, keepalive, length = data_pointer(data)
    out = checked_u64_array(length)
    if length:
        status = load_library().rollsum_hash_batch(
            pointer,
            length,
            seed,
            ctypes.cast(u64_pointer(out), ctypes.c_void_p),
            length,
        )
        check_status(status)
    return out


def final_hash(data: object, seed: int = DEFAULT_SEED) -> int:
    """Fast scan that returns only the final digest."""
    seed = _seed(seed)
    pointer, keepalive, length = data_pointer(data)
    digest = ctypes.c_uint64()
    status = load_library().rollsum_final(pointer, length, seed, ctypes.byref(digest))
    check_status(status)
    return digest.value


def hash_chunks(chunks: Iterable[object], seed: int = DEFAULT_SEED) -> array:
    """Hash a concatenated chunk stream and return the digest after each chunk."""
    hasher = RollingHash(seed)
    try:
        return hasher.update_chunks(chunks)
    finally:
        hasher.close()
