"""Public batch index API backed by the Rust cdylib.

Two element kinds are supported:

* ``"i64"`` — signed 64-bit integers (``array('q')``)
* ``"f64"`` — double precision floats (``array('d')``)

Any object implementing the buffer protocol (``array.array`` and, when
installed, NumPy ndarrays) is accepted; indices are always signed 64-bit.
"""

from __future__ import annotations

import array
import ctypes
from collections.abc import Sequence

from ._native import _lib, check_status

I64 = "i64"
F64 = "f64"

_TYPECODES = {
    I64: ("q", ctypes.c_int64, _lib.indexio_gather_i64, _lib.indexio_scatter_i64),
    F64: ("d", ctypes.c_double, _lib.indexio_gather_f64, _lib.indexio_scatter_f64),
}


def _kind_of(values) -> str:
    typecode = getattr(values, "typecode", None)
    for kind, (code, _, _, _) in _TYPECODES.items():
        if typecode == code:
            return kind
    if isinstance(values, (list, tuple)):
        if values and isinstance(values[0], float):
            return F64
        return I64
    # Buffer-protocol objects without a typecode (e.g. numpy): inspect itemsize/format.
    try:
        memoryview(values)
    except TypeError as exc:
        raise TypeError(
            "values must be an array.array('q'/'d') or a compatible buffer"
        ) from exc
    view = memoryview(values)
    if view.format == "q" and view.itemsize == 8:
        return I64
    if view.format == "d" and view.itemsize == 8:
        return F64
    raise TypeError(
        f"unsupported buffer format {view.format!r}; use array('q') (i64) or array('d') (f64)"
    )


def _as_typed_array(values, kind: str, name: str) -> array.array:
    code = _TYPECODES[kind][0]
    if isinstance(values, array.array):
        if values.typecode != code:
            raise TypeError(f"{name} must be an array of kind {kind} (typecode {code!r})")
        return values
    if not hasattr(values, "__buffer__") and not isinstance(values, memoryview):
        # Plain sequences (lists, tuples, ...): materialize a typed copy.
        copied = array.array(code)
        try:
            copied.extend(values)
        except (TypeError, ValueError, OverflowError) as exc:
            raise TypeError(f"{name} must contain values compatible with {kind}") from exc
        return copied
    view = memoryview(values)
    expected_format = _TYPECODES[kind][0]
    if view.format != expected_format or view.itemsize != 8:
        raise TypeError(f"{name} must be a contiguous {kind} buffer")
    copied = array.array(code)
    copied.extend(values)
    return copied


def _indices_buffer(indices: Sequence[int]) -> array.array:
    if isinstance(indices, array.array) and indices.typecode == "q":
        return indices
    buffer = array.array("q")
    try:
        buffer.extend(int(index) for index in indices)
    except (TypeError, ValueError, OverflowError) as exc:
        raise TypeError("indices must contain integers fitting in signed 64-bit") from exc
    return buffer


def _pointer(buffer: array.array, c_type):
    if len(buffer) == 0:
        # A zero-length buffer still needs a valid, non-null pointer for the
        # Rust null check; use a typed pointer to a dummy ctypes value.
        return ctypes.cast(ctypes.pointer(c_type()), ctypes.POINTER(c_type))
    return ctypes.cast(
        buffer.buffer_info()[0], ctypes.POINTER(c_type)
    )


def gather(source, indices: Sequence[int]) -> array.array:
    """Batch read: return values of ``source`` at each position in ``indices``.

    Negative indices count from the end. If any index is out of bounds the
    whole batch is rejected with an ``IndexError`` and nothing is returned.
    The output kind matches ``source`` (i64 or f64).
    """
    kind = _kind_of(source)
    code, c_type, gather_fn, _ = _TYPECODES[kind]
    source_buf = _as_typed_array(source, kind, "source")
    index_buf = _indices_buffer(indices)
    batch = len(index_buf)
    out = array.array(code, [0]) * batch if batch else array.array(code)

    status = gather_fn(
        _pointer(source_buf, c_type),
        len(source_buf),
        _pointer(index_buf, ctypes.c_int64),
        batch,
        _pointer(out, c_type),
    )
    check_status(status)
    return out


def scatter(target, indices: Sequence[int], values) -> None:
    """Batch write: place ``values`` into ``target`` at ``indices`` in place.

    Duplicate indices merge deterministically with last-write-wins in
    batch order, so a position can never retain two competing final values.
    All indices are validated first; an out-of-bounds index rejects the
    entire batch and ``target`` is left byte-for-byte unchanged.
    """
    kind = _kind_of(target)
    _, c_type, _, scatter_fn = _TYPECODES[kind]
    target_buf = _as_typed_array(target, kind, "target")
    value_buf = _as_typed_array(values, kind, "values")
    index_buf = _indices_buffer(indices)
    batch = len(index_buf)
    if len(value_buf) != batch:
        raise ValueError("values and indices must have the same length")

    status = scatter_fn(
        _pointer(target_buf, c_type),
        len(target_buf),
        _pointer(index_buf, ctypes.c_int64),
        _pointer(value_buf, c_type),
        batch,
    )
    check_status(status)


def merge_duplicates(target_length: int, indices: Sequence[int], values) -> dict:
    """Collapse a write batch into ``{normalized_position: final_value}``.

    The batch is applied through the same Rust scatter path (into a scratch
    array of length ``target_length``), so duplicate indices follow the
    stable last-write-wins rule and any out-of-bounds index rejects the
    whole batch with an ``IndexError``. Only positions actually written are
    present in the returned mapping.
    """
    if not isinstance(target_length, int) or target_length < 0:
        raise ValueError("target_length must be a non-negative integer")
    kind = _kind_of(values)
    code, c_type, _, scatter_fn = _TYPECODES[kind]
    value_buf = _as_typed_array(values, kind, "values")
    index_buf = _indices_buffer(indices)
    batch = len(index_buf)
    if len(value_buf) != batch:
        raise ValueError("values and indices must have the same length")

    scratch = array.array(code, [0]) * target_length
    # The scratch array captures final values after validation succeeds.
    status = scatter_fn(
        _pointer(scratch, c_type),
        target_length,
        _pointer(index_buf, ctypes.c_int64),
        _pointer(value_buf, c_type),
        batch,
    )
    check_status(status)

    merged: dict = {}
    for raw in index_buf:
        position = raw + target_length if raw < 0 else raw
        merged[position] = scratch[position]
    return merged
