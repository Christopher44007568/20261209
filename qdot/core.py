"""Public entry point: batched quantized dot products via the Rust backend."""

from __future__ import annotations

import array
import ctypes
from collections.abc import Sequence

from ._native import check_status, working_set_bytes, _lib

DEFAULT_CHUNK = 1024
DEFAULT_WORKERS = 4


def _as_float_array(values: Sequence[float] | array.array, name: str) -> array.array:
    if isinstance(values, array.array):
        if values.typecode != "f":
            raise TypeError(f"{name} must be a float32 array (typecode 'f')")
        return values
    flat = array.array("f")
    try:
        flat.extend(float(x) for x in values)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{name} must contain numeric values") from exc
    return flat


def batch_dot(
    a: Sequence[float] | array.array,
    b: Sequence[float] | array.array,
    n: int,
    dim: int,
    chunk: int = DEFAULT_CHUNK,
    workers: int = DEFAULT_WORKERS,
) -> array.array:
    """Compute ``n`` pairwise quantized dot products in Rust.

    ``a`` and ``b`` are row-major flat buffers of ``n * dim`` float32
    values. Returns an ``array.array('f')`` of length ``n``.

    Quantization (symmetric per-vector int8), the integer dot products and
    dequantization all run inside the Rust shared library.
    """
    if not isinstance(n, int) or n < 0:
        raise ValueError("n must be a non-negative integer")
    if not isinstance(dim, int) or dim <= 0:
        raise ValueError("dim must be a positive integer")
    if not isinstance(chunk, int) or chunk <= 0:
        raise ValueError("chunk must be a positive integer")
    if not isinstance(workers, int) or workers <= 0:
        raise ValueError("workers must be a positive integer")

    buf_a = _as_float_array(a, "a")
    buf_b = _as_float_array(b, "b")
    expected = n * dim
    if len(buf_a) != expected or len(buf_b) != expected:
        raise ValueError(f"a and b must each contain exactly {expected} float32 values")

    out = array.array("f", [0.0]) * n
    if n == 0:
        return out

    ptr_a = (ctypes.c_float * expected).from_buffer(buf_a)
    ptr_b = (ctypes.c_float * expected).from_buffer(buf_b)
    ptr_out = (ctypes.c_float * n).from_buffer(out)
    status = _lib.qdot_batch_f32(ptr_a, ptr_b, n, dim, chunk, workers, ptr_out)
    check_status(status)
    return out


def scratch_bytes(
    workers: int = DEFAULT_WORKERS,
    chunk: int = DEFAULT_CHUNK,
    dim: int = 256,
) -> int:
    """Total scratch memory across Rust worker threads, in bytes."""
    return working_set_bytes(workers, chunk, dim)

