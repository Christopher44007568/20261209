"""Minimal, dependency-free NPY v1.0 reader and writer.

Only the subset needed by the synchronizer is supported: little- and
big-endian numeric dtypes with the standard NumPy ``dtype.descr`` header
produced for 1-D arrays.  Tensors are stored flat, so shape metadata is not
required on the wire; the writer always emits a flat array and the reader
returns a :class:`array.array` of the matching width.
"""

from __future__ import annotations

import array
import struct
from pathlib import Path

from .errors import SnapshotFormatError

_MAGIC = b"\x93NUMPY"

# (array module typecode, struct item size, numpy kind character).
_TYPECODES = {
    "f8": ("d", 8),
    "f4": ("f", 4),
    "f2": ("e", 2),
    "i8": ("q", 8),
    "i4": ("i", 4),
    "i2": ("h", 2),
    "i1": ("b", 1),
    "u1": ("B", 1),
}

# Reverse lookup from (typecode, itemsize) to the numpy dtype string.
_TO_NUMPY = {
    ("d", 8): "f8",
    ("f", 4): "f4",
    ("q", 8): "i8",
    ("i", 4): "i4",
    ("h", 2): "i2",
    ("b", 1): "i1",
    ("B", 1): "u1",
}


def write_npy(path: str | Path, values: array.array) -> None:
    """Write a flat numeric array to ``path`` in NPY v1.0 format."""

    typecode = values.typecode
    itemsize = values.itemsize
    dtype = _TO_NUMPY.get((typecode, itemsize))
    if dtype is None:
        raise SnapshotFormatError(f"unsupported array typecode {typecode!r}")

    # array.array always uses the host byte order; the writer is little
    # endian on every supported platform and records that explicitly.
    header = "{'descr': '<%s', 'fortran_order': False, 'shape': (%d,), }" % (
        dtype,
        len(values),
    )
    header_bytes = header.encode("latin1")
    # Total header length must keep the file 64-byte aligned.
    prefix = len(_MAGIC) + 2 + 2
    pad = 64 - ((prefix + len(header_bytes) + 1) % 64)
    header_bytes += b" " * pad + b"\n"

    payload = values.tobytes()
    dst = Path(path)
    tmp = dst.with_name(dst.name + ".tmp")
    with open(tmp, "wb") as handle:
        handle.write(_MAGIC)
        handle.write(bytes([1, 0]))
        handle.write(struct.pack("<H", len(header_bytes)))
        handle.write(header_bytes)
        handle.write(payload)
        handle.flush()
    tmp.replace(dst)


class NpyChunkWriter:
    """Write a flat float64 NPY file one chunk at a time.

    The full tensor never needs to be resident: open with the total element
    count, append chunks in order and close to publish the file atomically.
    """

    def __init__(self, path: str | Path, num_elements: int) -> None:
        if num_elements <= 0:
            raise SnapshotFormatError("chunk writer needs a positive length")
        self._dst = Path(path)
        self._tmp = self._dst.with_name(self._dst.name + ".tmp")
        header = (
            "{'descr': '<f8', 'fortran_order': False, 'shape': (%d,), }"
            % num_elements
        )
        header_bytes = header.encode("latin1")
        prefix = len(_MAGIC) + 2 + 2
        pad = 64 - ((prefix + len(header_bytes) + 1) % 64)
        header_bytes += b" " * pad + b"\n"
        self._handle = open(self._tmp, "wb")
        self._handle.write(_MAGIC)
        self._handle.write(bytes([1, 0]))
        self._handle.write(struct.pack("<H", len(header_bytes)))
        self._handle.write(header_bytes)
        self._written = 0
        self._num_elements = num_elements
        self._closed = False

    def write(self, chunk: array.array) -> None:
        if chunk.typecode != "d":
            raise SnapshotFormatError("chunk writer only accepts float64 data")
        if self._written + len(chunk) > self._num_elements:
            raise SnapshotFormatError("chunk writer overflow")
        self._handle.write(chunk.tobytes())
        self._written += len(chunk)

    def close(self) -> Path:
        if self._written != self._num_elements:
            self._handle.close()
            self._tmp.unlink(missing_ok=True)
            raise SnapshotFormatError(
                f"chunk writer underflow {self._written}/{self._num_elements}"
            )
        self._handle.flush()
        self._handle.close()
        self._tmp.replace(self._dst)
        self._closed = True
        return self._dst

    def __enter__(self) -> "NpyChunkWriter":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if getattr(self, "_closed", False):
            return
        if exc_type is None:
            self.close()
            return
        if not self._handle.closed:
            self._handle.close()
        self._tmp.unlink(missing_ok=True)


def read_npy(path: str | Path) -> array.array:
    """Read a flat NPY v1.0 file back into an :class:`array.array`."""

    src = Path(path)
    typecode, itemsize, endian, data_offset, element_count = inspect_npy(src)
    with open(src, "rb") as handle:
        handle.seek(data_offset)
        raw = handle.read()

    if len(raw) % itemsize != 0:
        raise SnapshotFormatError(f"{src}: payload size is not item aligned")
    values = array.array(typecode)
    try:
        values.frombytes(raw)
    except (ValueError, TypeError) as exc:  # pragma: no cover - defensive
        raise SnapshotFormatError(f"{src}: {exc}") from exc

    if endian == ">" and itemsize > 1:
        values.byteswap()
    return values


def inspect_npy(path: str | Path):
    """Return layout metadata without loading the payload.

    Result: ``(typecode, itemsize, endian, data_offset, element_count)``
    where ``endian`` is ``"<"``, ``">"`` or ``"="``.
    """

    src = Path(path)
    with open(src, "rb") as handle:
        magic = handle.read(6)
        if magic != _MAGIC:
            raise SnapshotFormatError(f"{src}: missing NPY magic number")
        version = handle.read(2)
        major = version[0]
        if major == 1:
            (header_len,) = struct.unpack("<H", handle.read(2))
            data_offset = len(_MAGIC) + 2 + 2 + header_len
        elif major == 2:
            (header_len,) = struct.unpack("<I", handle.read(4))
            data_offset = len(_MAGIC) + 2 + 4 + header_len
        else:
            raise SnapshotFormatError(f"{src}: unsupported NPY version {major}")
        header = handle.read(header_len).decode("latin1")
        descr = _parse_descr(header)
        endian = descr[0] if descr[0] in "<>" else "="
        dtype = descr.lstrip("<>=|")
        info = _TYPECODES.get(dtype)
        if info is None:
            raise SnapshotFormatError(f"{src}: unsupported dtype {dtype!r}")
        typecode, itemsize = info
        payload_size = handle.seek(0, 2) - data_offset
    if payload_size % itemsize != 0:
        raise SnapshotFormatError(f"{src}: payload size is not item aligned")
    element_count = payload_size // itemsize
    return typecode, itemsize, endian, data_offset, element_count


def iter_npy_chunks(path: str | Path, chunk_elements: int):
    """Yield flat array chunks of at most ``chunk_elements`` items.

    Only one chunk is resident at a time, which keeps the merge working set
    independent of the total tensor length.
    """

    if chunk_elements <= 0:
        raise ValueError("chunk_elements must be positive")
    src = Path(path)
    typecode, itemsize, endian, data_offset, element_count = inspect_npy(src)
    with open(src, "rb") as handle:
        handle.seek(data_offset)
        remaining = element_count
        while remaining:
            take = min(chunk_elements, remaining)
            raw = handle.read(take * itemsize)
            if len(raw) != take * itemsize:
                raise SnapshotFormatError(f"{src}: truncated tensor payload")
            chunk = array.array(typecode)
            chunk.frombytes(raw)
            if endian == ">" and itemsize > 1:
                chunk.byteswap()
            yield chunk
            remaining -= take


def read_npy_segment(
    path: str | Path, start: int, count: int, out: array.array | None = None
) -> array.array:
    """Read ``count`` elements beginning at flat index ``start``.

    A short-lived, fixed-size view used by the streaming merge so that no
    member's full tensor is ever resident.
    """

    if start < 0 or count < 0:
        raise ValueError("start and count must be non-negative")
    src = Path(path)
    typecode, itemsize, endian, data_offset, total = inspect_npy(src)
    if start + count > total:
        raise SnapshotFormatError(f"{src}: segment exceeds tensor length")
    with open(src, "rb") as handle:
        handle.seek(data_offset + start * itemsize)
        raw = handle.read(count * itemsize)
    if len(raw) != count * itemsize:
        raise SnapshotFormatError(f"{src}: truncated tensor segment")
    if out is None:
        segment = array.array(typecode)
        segment.frombytes(raw)
    else:
        if out.typecode != typecode:
            raise SnapshotFormatError(
                f"{src}: reusable buffer typecode/length mismatch"
            )
        if len(out) == count:
            segment = out
            segment[:] = array.array(typecode)
            segment.frombytes(raw)
        else:
            segment = array.array(typecode)
            segment.frombytes(raw)
    if endian == ">" and itemsize > 1:
        segment.byteswap()
    return segment


def _parse_descr(header: str) -> str:
    for key in ("'descr'", '"descr"'):
        start = header.find(key)
        if start == -1:
            continue
        colon = header.find(":", start)
        quote_open = header.find(("'" if key[0] == "'" else '"'), colon + 1)
        quote_char = header[quote_open]
        quote_close = header.find(quote_char, quote_open + 1)
        return header[quote_open + 1 : quote_close]
    raise SnapshotFormatError("NPY header has no 'descr' field")
